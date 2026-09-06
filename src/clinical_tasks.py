"""
Clinically-actionable prediction tasks.

WHY THIS MODULE EXISTS
----------------------
Predicting tomorrow's stress *level* is the wrong benchmark. Daily stress is
strongly autocorrelated, so the parameter-free persistence rule ("tomorrow looks
like today") attains F1 = 0.667 and no model in this study beats it. A paper that
only reports the level task therefore reports a null - and, worse, a null that
says more about the target's autocorrelation than about the signals.

The tasks below are the ones a counsellor or an intervention system would act on,
and persistence has *no skill* on any of them by construction:

  SPIKE      today is not high, does the student cross into high stress tomorrow?
             Persistence always predicts "not high" here -> AUC 0.5.
  DIRECTION  does stress rise tomorrow, in either direction of the scale?
             Persistence always predicts "no change" -> AUC 0.5.
  RECOVERY   today is high, does the student come back down tomorrow?
             Persistence always predicts "still high" -> AUC 0.5.

These are pre-specified, not selected after the fact: all three are defined here,
all three are run, and all three are reported whatever they show. Rare-event
tasks are scored with average precision and top-decile lift alongside AUC,
because AUC alone flatters a 7.7%-base-rate problem.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import EXPERIMENT_ORDER, select_features

log = logging.getLogger("ssaqs.tasks")

HIGH_CUT = 67.0     # the "High stress" threshold used throughout the project


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------
def define_tasks(df):
    """Build the three binary tasks. Returns {name: (subset, y, description)}.

    Each task restricts to the population for which the question is meaningful,
    which is also exactly the population on which persistence is uninformative.
    """
    tasks = {}

    not_high = df[df["self_stress"] < HIGH_CUT].copy()
    tasks["spike"] = (
        not_high,
        (not_high["next_stress"] >= HIGH_CUT).astype(int).values,
        "Stress spike onset: today < %d, does tomorrow reach >= %d?" % (HIGH_CUT, HIGH_CUT),
    )

    d = df.copy()
    tasks["direction"] = (
        d,
        (d["next_stress"] > d["self_stress"]).astype(int).values,
        "Direction of change: does stress rise tomorrow?",
    )

    high = df[df["self_stress"] >= HIGH_CUT].copy()
    tasks["recovery"] = (
        high,
        (high["next_stress"] < HIGH_CUT).astype(int).values,
        "Recovery: today >= %d, does tomorrow fall below %d?" % (HIGH_CUT, HIGH_CUT),
    )
    return tasks


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def top_decile_lift(y, p, frac=0.10):
    """Fraction of positives captured by flagging the highest-risk `frac` of days.

    This is how a screening tool is actually judged: given the capacity to follow
    up on 10% of student-days, what share of spikes does the ranking catch?
    """
    n = max(1, int(round(len(y) * frac)))
    order = np.argsort(p)[::-1][:n]
    caught = float(np.sum(np.asarray(y)[order]))
    total = float(np.sum(y))
    if total == 0:
        return np.nan, np.nan
    recall = caught / total
    base = total / len(y)
    precision = caught / n
    return recall, (precision / base if base > 0 else np.nan)


def binary_metrics(y, p):
    """AUC, average precision, Brier score and top-decile screening utility."""
    y = np.asarray(y)
    out = {"n": int(len(y)), "n_positive": int(y.sum()),
           "base_rate": float(y.mean())}
    if len(np.unique(y)) < 2:
        return {**out, "auc": np.nan, "avg_precision": np.nan, "brier": np.nan,
                "top10_recall": np.nan, "top10_lift": np.nan}
    out["auc"] = float(roc_auc_score(y, p))
    out["avg_precision"] = float(average_precision_score(y, p))
    out["ap_over_base"] = out["avg_precision"] / out["base_rate"]
    out["brier"] = float(brier_score_loss(y, p))
    r, lift = top_decile_lift(y, p)
    out["top10_recall"] = r
    out["top10_lift"] = lift
    return out


# ---------------------------------------------------------------------------
# DeLong test for two correlated ROC curves
# ---------------------------------------------------------------------------
def _midrank(x):
    """Midranks used by the DeLong covariance estimator."""
    J = np.argsort(x)
    z = x[J]
    N = len(x)
    t = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, dtype=float)
    out[J] = t
    return out


def delong_test(y, p1, p2):
    """DeLong's test for the difference between two correlated AUCs.

    Both models score the same held-out samples, so their AUCs are correlated and
    an unpaired comparison would be wrong. Returns the two AUCs, the difference
    and a two-sided p-value.
    """
    y = np.asarray(y)
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        return {"auc_1": np.nan, "auc_2": np.nan, "diff": np.nan, "p_value": np.nan}

    # The estimator below indexes tz[:, :m] as the positive cases, so the samples
    # must be physically reordered positives-first; passing them in their original
    # order silently computes the AUC of an arbitrary subset.
    order = np.concatenate([np.where(pos)[0], np.where(neg)[0]])
    preds = np.vstack([p1[order], p2[order]])
    k = preds.shape[0]
    tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, m + n])
    for r in range(k):
        tx[r] = _midrank(preds[r, :m])
        ty[r] = _midrank(preds[r, m:])
        tz[r] = _midrank(preds[r])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    cov = np.atleast_2d(cov)
    L = np.array([[1, -1]])
    var = float(L @ cov @ L.T)
    diff = float(aucs[0] - aucs[1])
    if var <= 0:
        return {"auc_1": float(aucs[0]), "auc_2": float(aucs[1]), "diff": diff,
                "p_value": 1.0}
    z = diff / np.sqrt(var)
    return {"auc_1": float(aucs[0]), "auc_2": float(aucs[1]), "diff": diff,
            "z": float(z), "p_value": float(2 * stats.norm.sf(abs(z)))}


# ---------------------------------------------------------------------------
# LOSO driver
# ---------------------------------------------------------------------------
def run_binary_loso(d, feats, y, model, cfg, use_smote=True):
    """Leave-One-Subject-Out for one binary task, returning pooled OOF scores."""
    from sklearn.base import clone
    X = d[feats].values
    g = d["user_id"].values
    oof = np.full(len(d), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        if len(np.unique(y[tr])) < 2:
            oof[te] = float(y[tr].mean())          # degenerate fold: predict prior
            continue
        steps = [("scaler", StandardScaler())]
        counts = pd.Series(y[tr]).value_counts()
        if use_smote and counts.min() >= 2:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline
            steps.append(("smote", SMOTE(random_state=cfg.seed,
                                         k_neighbors=int(min(5, counts.min() - 1)))))
            steps.append(("model", clone(model)))
            pipe = ImbPipeline(steps)
        else:
            steps.append(("model", clone(model)))
            pipe = Pipeline(steps)
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    return np.nan_to_num(oof, nan=float(np.nanmean(y)))


def run_all_tasks(df, feature_cols, cfg, use_smote=True):
    """Run every model x experiment across all three clinical tasks.

    Returns ``(results_dataframe, oof_store)`` where oof_store[task][experiment]
    holds the pooled out-of-fold probabilities of that experiment's best model,
    for the DeLong comparisons and the ROC figure.
    """
    from models import get_classifiers
    tasks = define_tasks(df)
    models = get_classifiers(cfg.seed, cfg.fast)
    rows, oof_store, y_store = [], {}, {}

    for tname, (d, y, desc) in tasks.items():
        log.info("=" * 70)
        log.info("TASK %-9s %s", tname.upper(), desc)
        log.info("  n=%d, positives=%d (%.1f%%), participants=%d",
                 len(d), int(y.sum()), 100 * y.mean(), d["user_id"].nunique())
        if y.sum() < 20 or len(np.unique(y)) < 2:
            log.warning("  too few positive cases - task skipped")
            continue
        oof_store[tname], y_store[tname] = {}, y
        for exp in EXPERIMENT_ORDER:
            feats = select_features(feature_cols, exp)
            best_auc, best_oof, best_name = -np.inf, None, None
            all_oof = {}
            for mname, mdl in models.items():
                oof = run_binary_loso(d, feats, y, mdl, cfg, use_smote)
                all_oof[mname] = oof
                m = binary_metrics(y, oof)
                m.update({"task": tname, "task_description": desc,
                          "experiment": exp, "model": mname,
                          "smote": use_smote, "n_features": len(feats)})
                rows.append(m)
                if np.isfinite(m["auc"]) and m["auc"] > best_auc:
                    best_auc, best_oof, best_name = m["auc"], oof, mname
            # Every model's predictions are retained so the DeLong comparisons and
            # the per-participant breakdown can be recomputed without refitting.
            oof_store[tname][exp] = {"proba": best_oof, "model": best_name,
                                     "all": all_oof}
            log.info("  %-12s best=%-18s AUC=%.3f", exp, best_name, best_auc)

    res = pd.DataFrame(rows)
    return res, oof_store, y_store


def incremental_value(oof_store, y_store):
    """DeLong comparisons: does adding wearables to self-report actually help?

    This is the question that matters for deployment. Nobody would field a
    wearable-only system; the real test is whether physiology adds anything once
    yesterday's self-report is already in hand.
    """
    rows = []
    for task, store in oof_store.items():
        y = y_store[task]
        if "self_report" not in store:
            continue
        for other in ("wearable", "multimodal"):
            if other not in store:
                continue
            t = delong_test(y, store[other]["proba"], store["self_report"]["proba"])
            p = t["p_value"]
            better = "candidate" if t["diff"] > 0 else "self_report"
            rows.append({
                "task": task,
                "candidate": other,
                "candidate_model": store[other]["model"],
                "reference_model": store["self_report"]["model"],
                "auc_candidate": round(t["auc_1"], 4),
                "auc_self_report": round(t["auc_2"], 4),
                "auc_difference": round(t["diff"], 4),
                "delong_p": round(p, 5) if np.isfinite(p) else np.nan,
                "significant": bool(np.isfinite(p) and p < 0.05),
                "verdict": ("%s significantly better" % better)
                           if (np.isfinite(p) and p < 0.05)
                           else "no significant difference",
            })
            log.info("DeLong [%s] %s: %.3f vs %.3f (diff %+.3f), p=%.4g",
                     task, other, t["auc_1"], t["auc_2"], t["diff"], t["p_value"])
    return pd.DataFrame(rows)


def participant_heterogeneity(df, feature_cols, cfg, task="spike", use_smote=True):
    """Per-participant AUC for self-report vs multimodal on one task.

    Aggregate nulls can hide real heterogeneity: physiology may carry signal for
    some students and none for others. This reports the distribution rather than
    just its mean.
    """
    from models import get_classifiers
    tasks = define_tasks(df)
    if task not in tasks:
        return pd.DataFrame()
    d, y, _ = tasks[task]
    mdl = get_classifiers(cfg.seed)["RandomForest"]
    out = {}
    for exp in ("self_report", "multimodal"):
        out[exp] = run_binary_loso(d, select_features(feature_cols, exp), y, mdl,
                                   cfg, use_smote)
    rows = []
    for uid, idx in d.groupby("user_id").groups.items():
        pos = d.index.get_indexer(idx)
        yy = y[pos]
        if len(np.unique(yy)) < 2 or len(yy) < 10:
            continue
        r = {"user_id": uid, "n_days": len(yy), "n_positive": int(yy.sum())}
        for exp in out:
            r["auc_%s" % exp] = float(roc_auc_score(yy, out[exp][pos]))
        r["multimodal_gain"] = r["auc_multimodal"] - r["auc_self_report"]
        rows.append(r)
    res = pd.DataFrame(rows).sort_values("multimodal_gain", ascending=False)
    if len(res):
        n_help = int((res["multimodal_gain"] > 0).sum())
        log.info("heterogeneity [%s]: wearables help %d/%d participants "
                 "(median gain %+.3f)", task, n_help, len(res),
                 res["multimodal_gain"].median())
    return res


def persistence_skill_scores(df):
    """Skill of each task's persistence rule, proving it has none where claimed.

    Reported so the paper can state plainly that the level task and the clinical
    tasks are not the same problem: persistence is near-unbeatable on one and
    entirely uninformative on the others.
    """
    rows = []
    tasks = define_tasks(df)
    for tname, (d, y, desc) in tasks.items():
        if tname == "spike":
            pred = np.zeros(len(y))          # today not high -> predict not high
        elif tname == "recovery":
            pred = np.zeros(len(y))          # today high -> predict still high
        else:
            pred = np.zeros(len(y))          # predict no change
        acc = float((pred == y).mean())
        rows.append({"task": tname, "description": desc, "n": len(y),
                     "base_rate": float(y.mean()),
                     "persistence_accuracy": acc,
                     "persistence_auc": 0.5,
                     "persistence_recall_on_positives": 0.0,
                     "note": "persistence is constant on this task, so it "
                             "never identifies a single positive case"})
    return pd.DataFrame(rows)


def high_coverage_sensitivity(df, feature_cols, cfg, task="spike", use_smote=True):
    """Re-run one task on days with near-complete sensor coverage.

    The main cohort admits any day with at least one sensor family and imputes
    the rest, which trades statistical power against measurement quality. If the
    wearable signal is genuinely weak it should stay weak on the clean subset; if
    it strengthens, the aggregate null was partly an artifact of imputation.
    Either outcome is informative, so this runs regardless.
    """
    from models import get_classifiers
    probes = ["hrv_missing", "slp_missing", "act_missing", "stp_missing",
              "oxy_missing", "fbs_missing"]
    have = [c for c in probes if c in df.columns]
    if not have:
        return pd.DataFrame()

    d_all = df.copy()
    d_all["_n_missing"] = d_all[have].sum(axis=1)
    mdl = get_classifiers(cfg.seed)["RandomForest"]
    rows = []

    for label, max_missing in (("all days (main cohort)", len(have)),
                               ("<=2 families missing", 2),
                               ("complete sensor days", 0)):
        sub_all = d_all[d_all["_n_missing"] <= max_missing]
        tasks = define_tasks(sub_all)
        if task not in tasks:
            continue
        d, y, _ = tasks[task]
        if len(d) < 100 or y.sum() < 15 or d["user_id"].nunique() < 5:
            log.info("  coverage tier '%s': too small (n=%d, pos=%d) - skipped",
                     label, len(d), int(y.sum()))
            continue
        row = {"coverage_tier": label, "n": len(d), "n_positive": int(y.sum()),
               "base_rate": round(float(y.mean()), 4),
               "n_participants": int(d["user_id"].nunique())}
        for exp in EXPERIMENT_ORDER:
            oof = run_binary_loso(d, select_features(feature_cols, exp), y, mdl,
                                  cfg, use_smote)
            m = binary_metrics(y, oof)
            row["auc_%s" % exp] = round(m["auc"], 4) if np.isfinite(m["auc"]) else np.nan
        row["wearable_gain_vs_chance"] = round(row.get("auc_wearable", np.nan) - 0.5, 4)
        rows.append(row)
        log.info("  coverage tier %-24s n=%4d  self=%.3f  wear=%.3f  multi=%.3f",
                 label, len(d), row.get("auc_self_report", np.nan),
                 row.get("auc_wearable", np.nan), row.get("auc_multimodal", np.nan))
    return pd.DataFrame(rows)
