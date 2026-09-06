"""
External validation on the LifeSnaps cohort.

Tests whether the two central SSAQS claims replicate on an independent Fitbit
cohort (71 participants, Fitbit Sense, Apr 2021 - Jan 2022, daily EMA):

    C1  persistence ("tomorrow = today") matches or beats tuned classifiers
    C2  adding wearable features degrades rather than improves prediction

The protocol is identical to the SSAQS analysis - subject-wise LOSO, pooled
out-of-fold metrics, the same learners and seed - and nothing is re-tuned for
this cohort, because re-tuning would make a replication test meaningless.

The target differs by necessity: LifeSnaps records affect as a binary SEMA item
(TENSE/ANXIOUS) rather than a 0-100 scale, so the three-class level task does not
transfer and the binary next-day question is used instead. That is a limitation
for exact comparability and a strength for generality - a claim that survives a
change of cohort *and* of measurement instrument is the stronger claim.

Both outcomes are reported. Failure to replicate would bound the SSAQS
conclusions, which is worth knowing just as much.
"""
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import clinical_tasks as ct
import lifesnaps_loader as LS
from utils import DATA_DIR, save_table, set_plot_style, set_seed, setup_logging

log = logging.getLogger("ssaqs.lifesnaps.run")
SEED = 42
ZIP = DATA_DIR / "external" / "lifesnaps.zip"


def pipe(kind):
    m = (LogisticRegression(penalty="l2", C=1.0, max_iter=3000, random_state=SEED)
         if kind == "LogisticRegression"
         else RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                     random_state=SEED, n_jobs=-1))
    return Pipeline([("s", StandardScaler()), ("m", m)])


def loso(df, feats, y, kind):
    """Subject-wise LOSO; returns pooled out-of-fold labels and probabilities."""
    X = df[feats].values
    g = df["user_id"].values
    pred = np.zeros(len(y), dtype=int)
    proba = np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        if len(np.unique(y[tr])) < 2:
            pred[te] = int(round(float(y[tr].mean())))
            proba[te] = float(y[tr].mean())
            continue
        m = pipe(kind)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        proba[te] = m.predict_proba(X[te])[:, 1]
    return pred, np.nan_to_num(proba, nan=float(y.mean()))


def sc(y, pred, proba=None):
    d = {"accuracy": accuracy_score(y, pred),
         "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
         "mcc": matthews_corrcoef(y, pred)}
    if proba is not None and len(np.unique(y)) > 1:
        d["auc"] = roc_auc_score(y, proba)
        d["avg_precision"] = average_precision_score(y, proba)
    return d


def main():
    setup_logging(logfile="lifesnaps.log")
    set_seed(SEED)
    set_plot_style()

    if not ZIP.exists():
        log.error("LifeSnaps archive missing at %s - run fetch_lifesnaps.sh", ZIP)
        sys.exit(1)

    raw = LS.load_daily(ZIP)
    cohort, sr_cols, wear_cols, report = LS.build_cohort(raw)
    cohort, sr_cols = LS.add_dynamics(cohort, sr_cols)
    cohort = LS.make_next_day(cohort)
    # Impute BOTH groups: the self-report dynamics (rolling means, deltas,
    # expanding statistics) are undefined for a participant's first few days, so
    # imputing only the wearable columns leaves NaNs in Group A.
    cohort, all_cols = LS.impute(cohort, sr_cols + wear_cols)
    wear_cols = [c for c in all_cols if c.startswith(("hrv_", "slp_", "act_",
                                                      "stp_", "oxy_", "fbs_"))]
    sr_cols = [c for c in all_cols if c.startswith(("sr_", "cal_"))]
    mm_cols = sr_cols + wear_cols
    log.info("discovery report: %s", report)

    y = cohort["next_affect"].astype(int).values
    log.info("modelling cohort: %d pairs, %d participants, positive rate %.3f",
             len(y), cohort["user_id"].nunique(), y.mean())

    # ---- C1 + C2 ---------------------------------------------------------
    rows, scores = [], {}
    persist = cohort["self_affect"].astype(int).values
    rows.append({"model": "Persistence (tomorrow = today)", "features": "-",
                 **sc(y, persist, persist.astype(float))})
    log.info("persistence: acc=%.4f f1=%.4f mcc=%.4f",
             rows[-1]["accuracy"], rows[-1]["f1_weighted"], rows[-1]["mcc"])

    for kind in ("LogisticRegression", "RandomForest"):
        for gname, feats in (("self_report", sr_cols), ("wearable", wear_cols),
                             ("multimodal", mm_cols)):
            if not feats:
                continue
            pred, proba = loso(cohort, feats, y, kind)
            scores[(kind, gname)] = proba
            rows.append({"model": kind, "features": gname, **sc(y, pred, proba)})
            log.info("  %-19s %-12s acc=%.4f mcc=%.4f auc=%.4f", kind, gname,
                     rows[-1]["accuracy"], rows[-1]["mcc"], rows[-1].get("auc", np.nan))

    res = pd.DataFrame(rows).round(4)
    res.insert(0, "cohort", "LifeSnaps")
    save_table(res, "table41_lifesnaps_results")

    # DeLong: multimodal vs self-report, per learner
    dl = []
    for kind in ("LogisticRegression", "RandomForest"):
        if (kind, "self_report") in scores and (kind, "multimodal") in scores:
            t = ct.delong_test(y, scores[(kind, "multimodal")],
                               scores[(kind, "self_report")])
            dl.append({"cohort": "LifeSnaps", "model": kind,
                       "auc_multimodal": round(t["auc_1"], 4),
                       "auc_self_report": round(t["auc_2"], 4),
                       "difference": round(t["diff"], 4),
                       "delong_p": round(t["p_value"], 5),
                       "wearables_degrade": bool(t["diff"] < 0),
                       "significant": bool(np.isfinite(t["p_value"]) and t["p_value"] < 0.05)})
            log.info("DeLong %s: multimodal %.4f vs self-report %.4f "
                     "(diff %+.4f, p=%.4g)", kind, t["auc_1"], t["auc_2"],
                     t["diff"], t["p_value"])
    dlt = pd.DataFrame(dl)
    if len(dlt):
        save_table(dlt, "table42_lifesnaps_degradation")

    # ---- replication verdict --------------------------------------------
    models_only = res[res["model"] != "Persistence (tomorrow = today)"]
    pers_mcc = float(res[res["model"].str.startswith("Persistence")]["mcc"].iloc[0])
    pers_acc = float(res[res["model"].str.startswith("Persistence")]["accuracy"].iloc[0])
    best_mcc = float(models_only["mcc"].max())
    best_acc = float(models_only["accuracy"].max())
    c1 = bool(pers_mcc >= best_mcc)
    c2 = bool(len(dlt) and dlt["wearables_degrade"].all())

    verdict = pd.DataFrame([
        {"claim": "C1: persistence >= best tuned model",
         "ssaqs": "HOLDS (MCC 0.414 vs 0.393)",
         "lifesnaps": "%s (MCC %.3f vs %.3f; acc %.3f vs %.3f)"
                      % ("HOLDS" if c1 else "does NOT hold", pers_mcc, best_mcc,
                         pers_acc, best_acc),
         "replicated": c1},
        {"claim": "C2: adding wearables degrades AUC",
         "ssaqs": "HOLDS (p<1e-5, all 7 thresholds)",
         "lifesnaps": ("HOLDS in %d/%d learners"
                       % (int(dlt["wearables_degrade"].sum()), len(dlt)))
                      if len(dlt) else "not testable",
         "replicated": c2},
    ])
    save_table(verdict, "table43_replication_verdict")

    print("\n" + "=" * 94)
    print("EXTERNAL VALIDATION - LifeSnaps")
    print("=" * 94)
    print("cohort: %(n_rows)d participant-days, %(n_participants)d participants, "
          "positive rate %(positive_rate).3f" % report)
    print("target: %s (binary SEMA item)  |  %s" % (report["target"], report["date_range"]))
    print("features: self-report=%d  wearable=%d" % (len(sr_cols), len(wear_cols)))
    print("\n--- Results ---")
    print(res.to_string(index=False))
    if len(dlt):
        print("\n--- C2: DeLong, multimodal vs self-report ---")
        print(dlt.to_string(index=False))
    print("\n--- REPLICATION VERDICT ---")
    print(verdict.to_string(index=False))
    print("\nLIFESNAPS_DONE")


if __name__ == "__main__":
    main()
