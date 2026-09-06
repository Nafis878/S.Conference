"""
Why wearables cannot help: a predictability budget, and how the field's protocol
manufactures signal from participant identity.

Three contributions, in increasing order of generality.

1. THE PREDICTABILITY BUDGET
   Daily self-reported stress decomposes into a between-person component (who the
   participant is), a within-person autoregressive component (persistence), and
   an unexplained remainder. Only the remainder is territory a wearable could
   ever claim. Measuring the budget converts "wearables did not help here" into
   "here is the share of variance any wearable would have to explain, and here is
   how much of it they explain."

2. THE IDENTITY-LEAKAGE MECHANISM
   The between-person component is large. Under subject-wise (LOSO) evaluation it
   is unreachable, because a held-out participant's mean is unknown. Under k-fold
   or a random split - the protocols used by ~90% of this literature - it is
   fully reachable, because the same participant appears in training and test.
   Wearable features are strongly person-specific (resting heart rate, habitual
   step count, sleep duration), so they function as a participant fingerprint.
   A model can therefore look up "which person is this" and inherit the
   between-person share of the variance *without any relationship to daily
   stress dynamics whatsoever*.

   `null_identity_experiment` demonstrates this directly: it builds synthetic
   "wearable" features that carry participant identity and nothing else - they
   are generated independently of every daily stress value - and shows that the
   field's protocol reports substantial apparent skill while subject-wise
   evaluation correctly reports none.

3. A REUSABLE DIAGNOSTIC
   `persistence_report` runs on any (participant, time, outcome) series and
   returns the numbers a reader needs before believing a reported accuracy: the
   naive baselines, the ICC, the autocorrelation, the predictability budget, and
   the minimum detectable effect at that sample size.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("ssaqs.predictability")


# ---------------------------------------------------------------------------
# 1. Variance decomposition
# ---------------------------------------------------------------------------
def variance_components(df, value_col="self_stress", group_col="user_id"):
    """One-way random-effects decomposition of an outcome into between/within.

    Uses the standard ANOVA estimator with the unbalanced-design correction n0,
    since participants contribute different numbers of days.
    """
    g = df.groupby(group_col)[value_col]
    means, ns = g.mean(), g.size()
    y = df[value_col].values
    k, N = len(ns), len(y)
    if k < 2 or N <= k:
        return {}
    grand = float(np.mean(y))
    ms_between = float((ns * (means - grand) ** 2).sum() / (k - 1))
    ms_within = float(g.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum() / (N - k))
    n0 = float((N - (ns ** 2).sum() / N) / (k - 1))
    var_b = max(0.0, (ms_between - ms_within) / n0)
    var_w = ms_within
    icc = var_b / (var_b + var_w) if (var_b + var_w) > 0 else np.nan

    phis = []
    for _, s in g:
        a = s.values
        if len(a) > 10 and np.std(a[:-1]) > 1e-9:
            phis.append(np.corrcoef(a[:-1], a[1:])[0, 1])
    phi = float(np.nanmedian(phis)) if phis else np.nan

    return {"var_between": var_b, "var_within": var_w, "icc": icc,
            "median_ar1_phi": phi, "n_participants": int(k), "n_observations": int(N)}


def predictability_budget(vc):
    """Split the outcome variance into what each information source can address.

    between-person   reachable only if the participant is already known
    autocorrelation  reachable by persistence, needs no model
    remainder        the only share a wearable signal could ever explain
    """
    icc, phi = vc["icc"], vc["median_ar1_phi"]
    between = 100.0 * icc
    ar = 100.0 * (1 - icc) * (phi ** 2)
    rest = 100.0 - between - ar
    return pd.DataFrame([
        {"component": "Between-person (who the participant is)",
         "share_pct": round(between, 1),
         "reachable_under_LOSO": "No - a held-out participant's mean is unknown",
         "reachable_under_kfold": "YES - same participant appears in training"},
        {"component": "Within-person autocorrelation (persistence)",
         "share_pct": round(ar, 1),
         "reachable_under_LOSO": "Yes - needs no model at all",
         "reachable_under_kfold": "Yes"},
        {"component": "Unexplained day-to-day variation",
         "share_pct": round(rest, 1),
         "reachable_under_LOSO": "Only this is available to a wearable signal",
         "reachable_under_kfold": "Same"},
    ])


# ---------------------------------------------------------------------------
# 2. The identity-leakage experiment
# ---------------------------------------------------------------------------
def make_identity_only_features(df, n_features=20, noise=1.0, seed=42,
                                group_col="user_id"):
    """Synthetic features carrying participant identity and nothing else.

    Each participant is assigned a random constant per feature, plus independent
    day-level noise. By construction these features are generated WITHOUT
    reference to any stress value, so their mutual information with daily stress
    is zero. They mimic the one property real wearable features genuinely have:
    they are far more similar within a person than between people.
    """
    rng = np.random.default_rng(seed)
    users = df[group_col].values
    uniq = np.unique(users)
    person_effect = {u: rng.normal(0, 1, n_features) for u in uniq}
    X = np.vstack([person_effect[u] for u in users])
    X = X + rng.normal(0, noise, X.shape)
    return pd.DataFrame(X, columns=["idfeat_%02d" % i for i in range(n_features)],
                        index=df.index)


def evaluate_protocols(X, y, groups, seed=42):
    """Score identical data under subject-wise and participant-mixing protocols."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score
    from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    def model():
        return Pipeline([("s", StandardScaler()),
                         ("m", RandomForestClassifier(n_estimators=200,
                                                      min_samples_leaf=2,
                                                      random_state=seed, n_jobs=-1))])

    out = {}
    for name, splits in (
            ("Random 10-fold (field standard)",
             list(StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y))),
            ("LOSO (subject-wise)",
             list(LeaveOneGroupOut().split(X, y, groups)))):
        # Integer dtype, not object: sklearn's metrics reject an object array of
        # ints as a "mix of binary and unknown targets".
        pred = np.zeros(len(y), dtype=int)
        proba = np.full(len(y), np.nan)
        for tr, te in splits:
            if len(np.unique(y[tr])) < 2:
                pred[te] = int(pd.Series(y[tr]).mode().iloc[0])
                proba[te] = float(np.mean(y[tr] == 1))
                continue
            m = model()
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
            cls = list(m.named_steps["m"].classes_)
            p = m.predict_proba(X[te])
            proba[te] = p[:, cls.index(1)] if 1 in cls else 0.0
        out[name] = {
            "accuracy": accuracy_score(y, pred),
            "mcc": matthews_corrcoef(y, pred),
            "auc": roc_auc_score(y, np.nan_to_num(proba, nan=float(np.mean(y)))),
        }
    return out


def null_identity_experiment(df, target_col="target_binary", group_col="user_id",
                             n_features=20, n_repeats=5, seed=42):
    """How much apparent skill does the field's protocol invent from identity alone?

    Returns a per-repeat frame. Any AUC above 0.5 under the k-fold protocol is
    entirely spurious: the features were generated independently of the outcome.
    """
    rows = []
    y = df[target_col].astype(int).values
    groups = df[group_col].values
    for r in range(n_repeats):
        X = make_identity_only_features(df, n_features, seed=seed + r,
                                        group_col=group_col).values
        res = evaluate_protocols(X, y, groups, seed=seed + r)
        for protocol, m in res.items():
            rows.append({"repeat": r, "protocol": protocol, **m})
        log.info("  repeat %d | k-fold AUC=%.3f  LOSO AUC=%.3f", r,
                 res["Random 10-fold (field standard)"]["auc"],
                 res["LOSO (subject-wise)"]["auc"])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. The reusable diagnostic
# ---------------------------------------------------------------------------
def minimum_detectable_auc(n_pos, n_neg, power=0.80, alpha=0.05, rho=0.9,
                           base_auc=0.75, seed=42, n_sim=300):
    """Smallest AUC improvement detectable by a DeLong test at this sample size."""
    from scipy.stats import norm
    import clinical_tasks as ct
    rng = np.random.default_rng(seed)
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
            t = ct.delong_test(yy, b, a)
            if np.isfinite(t["p_value"]) and t["p_value"] < alpha and t["diff"] > 0:
                hits += 1
        if hits / n_sim >= power:
            return float(round(diff, 3))
    return float("nan")


def persistence_report(df, value_col, group_col, time_col, bins=None,
                       class_names=None):
    """The numbers a reader needs before believing any reported accuracy.

    Run this on your own data before claiming a model works. It reports the naive
    baselines the model must beat, the variance structure that determines how
    much room a new sensor could possibly have, and the smallest effect the
    sample size can actually resolve.
    """
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

    d = df.sort_values([group_col, time_col]).copy()
    g = d.groupby(group_col)[value_col]
    d["_next"] = g.shift(-1)
    gap = d.groupby(group_col)[time_col].shift(-1) - d[time_col]
    if hasattr(gap, "dt"):
        gap = gap.dt.days
    d = d[(gap == 1) & d["_next"].notna()]

    vc = variance_components(d, value_col, group_col)
    out = {"n_observations": len(d), "n_participants": int(d[group_col].nunique()),
           **vc}

    if bins is not None:
        names = list(class_names) if class_names else ["Low", "Medium", "High"]
        truth = pd.cut(d["_next"], bins=list(bins), labels=names).astype(object)
        today = pd.cut(d[value_col], bins=list(bins), labels=names).astype(object)
        m = pd.notna(truth) & pd.notna(today)
        maj = pd.Series(truth[m]).mode().iloc[0]
        out["persistence_accuracy"] = accuracy_score(truth[m], today[m])
        out["persistence_f1"] = f1_score(truth[m], today[m], average="weighted",
                                         zero_division=0)
        out["persistence_mcc"] = matthews_corrcoef(truth[m], today[m])
        out["majority_accuracy"] = accuracy_score(truth[m], [maj] * int(m.sum()))
        out["majority_class"] = maj

    budget = predictability_budget(vc) if vc else None
    return out, budget
