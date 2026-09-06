"""Core diagnostics. Dependency-light so it can drop into any analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["variance_components", "predictability_budget", "persistence_report",
           "identity_leakage_check", "minimum_detectable_auc"]


# ---------------------------------------------------------------------------
def variance_components(df, value_col, group_col):
    """Decompose an outcome into between-participant and within-participant variance.

    Uses the one-way random-effects ANOVA estimator with the unbalanced-design
    correction, since participants rarely contribute equal numbers of days.

    The ICC matters because it is exactly the share of variance that a
    participant-mixing protocol can hand a model for free.
    """
    g = df.groupby(group_col)[value_col]
    means, ns = g.mean(), g.size()
    y = df[value_col].dropna().values
    k, N = len(ns), len(y)
    if k < 2 or N <= k:
        return {}
    grand = float(np.mean(y))
    ms_b = float((ns * (means - grand) ** 2).sum() / (k - 1))
    ms_w = float(g.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum() / (N - k))
    n0 = float((N - (ns ** 2).sum() / N) / (k - 1))
    var_b = max(0.0, (ms_b - ms_w) / n0)
    icc = var_b / (var_b + ms_w) if (var_b + ms_w) > 0 else np.nan

    phis = []
    for _, s in g:
        a = s.dropna().values
        if len(a) > 10 and np.std(a[:-1]) > 1e-9:
            phis.append(np.corrcoef(a[:-1], a[1:])[0, 1])
    return {"var_between": var_b, "var_within": ms_w, "icc": icc,
            "median_ar1_phi": float(np.nanmedian(phis)) if phis else np.nan,
            "n_participants": int(k), "n_observations": int(N)}


def predictability_budget(vc):
    """Share of outcome variance addressable by each information source."""
    icc, phi = vc.get("icc", np.nan), vc.get("median_ar1_phi", np.nan)
    if not np.isfinite(icc) or not np.isfinite(phi):
        return pd.DataFrame()
    between = 100.0 * icc
    ar = 100.0 * (1 - icc) * phi ** 2
    return pd.DataFrame([
        {"component": "Between-person (identity)", "share_pct": round(between, 1),
         "note": "Unreachable under subject-wise CV; free under k-fold"},
        {"component": "Within-person autocorrelation", "share_pct": round(ar, 1),
         "note": "Captured by persistence; needs no model"},
        {"component": "Unexplained day-to-day", "share_pct": round(100 - between - ar, 1),
         "note": "The only share a new sensor could explain"},
    ])


# ---------------------------------------------------------------------------
def persistence_report(df, value_col, group_col, time_col, bins=None,
                       class_names=("Low", "Medium", "High"), horizon=1):
    """Everything a reader needs before believing a reported accuracy.

    Returns a one-row DataFrame with the naive baselines the model must beat, the
    variance structure that bounds how much a new sensor could contribute, and
    the autocorrelation that makes persistence strong.
    """
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

    d = df.dropna(subset=[value_col]).sort_values([group_col, time_col]).copy()
    g = d.groupby(group_col)
    d["_next"] = g[value_col].shift(-horizon)
    gap = g[time_col].shift(-horizon) - d[time_col]
    if hasattr(gap, "dt"):
        gap = gap.dt.days
    d = d[(gap == horizon) & d["_next"].notna()]
    if d.empty:
        raise ValueError("no consecutive (t, t+%d) pairs found" % horizon)

    vc = variance_components(d, value_col, group_col)
    out = {"n_pairs": len(d), "n_participants": int(d[group_col].nunique()), **vc}

    if bins is not None:
        names = list(class_names)
        truth = pd.cut(d["_next"], bins=list(bins), labels=names).astype(object)
        today = pd.cut(d[value_col], bins=list(bins), labels=names).astype(object)
        m = pd.notna(truth) & pd.notna(today)
        maj = pd.Series(truth[m]).mode().iloc[0]
        out.update({
            "persistence_accuracy": accuracy_score(truth[m], today[m]),
            "persistence_f1_weighted": f1_score(truth[m], today[m],
                                                average="weighted", zero_division=0),
            "persistence_mcc": matthews_corrcoef(truth[m], today[m]),
            "majority_accuracy": accuracy_score(truth[m], [maj] * int(m.sum())),
            "majority_class": maj,
        })
        out["WARNING"] = ("A model must beat persistence_mcc=%.3f, not merely "
                          "majority_accuracy=%.3f" % (out["persistence_mcc"],
                                                      out["majority_accuracy"]))
    return pd.DataFrame([out])


# ---------------------------------------------------------------------------
def identity_leakage_check(X, y, groups, n_estimators=150, seed=42):
    """Measure how much apparent skill a participant-mixing protocol invents.

    Scores the same data under random 10-fold and under subject-wise LOSO. A
    large gap means the features encode participant identity and the k-fold
    figure is partly a person lookup rather than a prediction.

    As a reference point, features carrying identity and NO outcome information
    produced a gap of +0.21 AUC in the study this package accompanies.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)

    def model():
        return Pipeline([("s", StandardScaler()),
                         ("m", RandomForestClassifier(n_estimators=n_estimators,
                                                      min_samples_leaf=3,
                                                      random_state=seed, n_jobs=-1))])
    res = {}
    for name, splits in (
            ("kfold_10", list(StratifiedKFold(10, shuffle=True,
                                              random_state=seed).split(X, y))),
            ("loso", list(LeaveOneGroupOut().split(X, y, groups)))):
        p = np.zeros(len(y), dtype=float)
        for tr, te in splits:
            if len(np.unique(y[tr])) < 2:
                p[te] = float(y[tr].mean())
                continue
            m = model()
            m.fit(X[tr], y[tr])
            cls = list(m.named_steps["m"].classes_)
            pr = m.predict_proba(X[te])
            p[te] = pr[:, cls.index(1)] if 1 in cls else 0.0
        res["auc_" + name] = roc_auc_score(y, p)

    gap = res["auc_kfold_10"] - res["auc_loso"]
    res["identity_leakage_auc"] = gap
    res["verdict"] = ("SEVERE - most of the k-fold result is identity" if gap > 0.15
                      else "MODERATE - report subject-wise results" if gap > 0.05
                      else "LOW - protocol choice matters little here")
    return pd.DataFrame([res])


# ---------------------------------------------------------------------------
def minimum_detectable_auc(n_pos, n_neg, power=0.80, alpha=0.05, rho=0.9,
                           base_auc=0.75, n_sim=200, seed=42):
    """Smallest AUC gain a DeLong test could detect at this sample size.

    Reported because small cohorts routinely cannot resolve the one- and
    two-point improvements the literature claims.
    """
    from scipy.stats import norm
    rng = np.random.default_rng(seed)

    def delong_p(y, p1, p2):
        pos, neg = y == 1, y == 0
        m, n = int(pos.sum()), int(neg.sum())
        if m == 0 or n == 0:
            return np.nan, np.nan
        order = np.concatenate([np.where(pos)[0], np.where(neg)[0]])
        preds = np.vstack([p1[order], p2[order]])

        def midrank(x):
            J = np.argsort(x); z = x[J]; N = len(x); t = np.zeros(N)
            i = 0
            while i < N:
                j = i
                while j < N and z[j] == z[i]:
                    j += 1
                t[i:j] = 0.5 * (i + j - 1) + 1
                i = j
            o = np.empty(N); o[J] = t
            return o

        k = 2
        tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, m + n])
        for r in range(k):
            tx[r] = midrank(preds[r, :m]); ty[r] = midrank(preds[r, m:])
            tz[r] = midrank(preds[r])
        aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
        v01 = (tz[:, :m] - tx) / n
        v10 = 1.0 - (tz[:, m:] - ty) / m
        cov = np.atleast_2d(np.cov(v01) / m + np.cov(v10) / n)
        L = np.array([[1, -1]])
        var = float(L @ cov @ L.T)
        diff = float(aucs[0] - aucs[1])
        if var <= 0:
            return diff, 1.0
        z = diff / np.sqrt(var)
        return diff, float(2 * norm.sf(abs(z)))

    for diff in np.arange(0.01, 0.21, 0.01):
        hits = 0
        for _ in range(n_sim):
            mu0 = np.sqrt(2) * norm.ppf(base_auc)
            mu1 = np.sqrt(2) * norm.ppf(min(base_auc + diff, 0.999))
            zp, zn = rng.normal(0, 1, n_pos), rng.normal(0, 1, n_neg)
            ep, en = rng.normal(0, 1, n_pos), rng.normal(0, 1, n_neg)
            a = np.r_[mu0 + zp, zn]
            b = np.r_[mu1 + rho * zp + np.sqrt(1 - rho ** 2) * ep,
                      rho * zn + np.sqrt(1 - rho ** 2) * en]
            yy = np.r_[np.ones(n_pos), np.zeros(n_neg)]
            d, p = delong_p(yy, b, a)
            if np.isfinite(p) and p < alpha and d > 0:
                hits += 1
        if hits / n_sim >= power:
            return float(round(diff, 3))
    return float("nan")
