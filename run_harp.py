"""
Evaluate HARP against every baseline under the identical LOSO protocol.

Runs the full ablation ladder so any gain is attributable rather than asserted:

    persistence              phi = 1, no personal mean, no learned correction
    HARP-anchor (pop phi)    population phi only, no personalisation
    HARP-anchor              + per-participant shrunken mu and phi
    HARP-full                + learned residual correction (self-report features)
    HARP-full (multimodal)   + wearable features in the correction

Everything is scored on the same cohort, the same folds and the same seed as
main.py, and compared with paired Wilcoxon tests over per-participant scores.
"""
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             matthews_corrcoef, mean_absolute_error,
                             roc_auc_score, average_precision_score)
from sklearn.model_selection import LeaveOneGroupOut

import clinical_tasks as ct
import data_loader as dl
import feature_engineering as fe
import harp as H
import models as M
from utils import (ABS_BINS, CLASS_NAMES, Config, MODEL_DIR, save_table,
                   select_features, set_plot_style, set_seed, setup_logging)

log = logging.getLogger("ssaqs.harp.run")


def loso_harp(df, feature_cols, use_residual=True, kappa_mu=H.KAPPA_MU,
              kappa_phi=H.KAPPA_PHI, seed=42, personalize=True):
    """LOSO predictions from HARP. Returns continuous predictions per row."""
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    oof = np.full(len(df), np.nan)
    groups = df["user_id"].values
    for tr, te in LeaveOneGroupOut().split(df, df["target"].values, groups):
        model = H.HARP(
            residual_model=H.make_residual_model(seed) if use_residual else None,
            kappa_mu=kappa_mu if personalize else 1e9,
            kappa_phi=kappa_phi if personalize else 1e9,
            seed=seed)
        model.fit(df.iloc[tr], feature_cols)
        oof[te] = model.predict(df.iloc[te])
    return oof


def score_continuous(df, pred, label):
    """Score a continuous next-day prediction on the 3-class level task."""
    truth = df["target"].astype(object).values
    cls = H.to_classes(pred, ABS_BINS, CLASS_NAMES).astype(object)
    m = pd.notna(cls) & pd.notna(truth)
    return {
        "method": label,
        "mae": mean_absolute_error(df["next_stress"].values[m], pred[m]),
        "accuracy": accuracy_score(truth[m], cls[m]),
        "f1_weighted": f1_score(truth[m], cls[m], average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(truth[m], cls[m]),
        "kappa": cohen_kappa_score(truth[m], cls[m]),
    }


def per_participant_scores(df, pred):
    """Per-participant accuracy, for the paired significance tests."""
    truth = df["target"].astype(object).values
    cls = H.to_classes(pred, ABS_BINS, CLASS_NAMES).astype(object)
    out = {}
    for uid, idx in df.groupby("user_id").groups.items():
        pos = df.index.get_indexer(idx)
        m = pd.notna(cls[pos]) & pd.notna(truth[pos])
        if m.sum():
            out[uid] = accuracy_score(truth[pos][m], cls[pos][m])
    return out


def main():
    setup_logging(logfile="harp.log")
    set_seed()
    set_plot_style()
    cfg = Config()

    df, fc = fe.build_features(dl.make_targets(dl.build_dataset(cfg), cfg), cfg,
                               save=False)
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    SR = select_features(fc, "self_report")
    MM = select_features(fc, "multimodal")

    rows, per_part, preds = [], {}, {}

    # --- baseline: persistence -------------------------------------------
    pers = df["self_stress"].values.astype(float)
    rows.append(score_continuous(df, pers, "Persistence (phi=1)"))
    per_part["Persistence (phi=1)"] = per_participant_scores(df, pers)
    preds["Persistence (phi=1)"] = pers

    # --- ablation ladder --------------------------------------------------
    ladder = [
        ("HARP-anchor, population phi", dict(use_residual=False, personalize=False)),
        ("HARP-anchor, personalised",   dict(use_residual=False, personalize=True)),
    ]
    for label, kw in ladder:
        log.info("running %s ...", label)
        p = loso_harp(df, SR, **kw)
        rows.append(score_continuous(df, p, label))
        per_part[label] = per_participant_scores(df, p)
        preds[label] = p

    for label, feats in (("HARP-full (self-report)", SR),
                         ("HARP-full (multimodal)", MM)):
        log.info("running %s ...", label)
        p = loso_harp(df, feats, use_residual=True, personalize=True)
        rows.append(score_continuous(df, p, label))
        per_part[label] = per_participant_scores(df, p)
        preds[label] = p

    res = pd.DataFrame(rows).round(4)

    # --- reference: the best classifiers from the main study ---------------
    ref = pd.read_csv("outputs/tables/table3_classification_results.csv")
    ref = ref[(ref["evaluation"] == "LOSO")]
    best_ref = ref.loc[ref.groupby("experiment")["f1_weighted"].idxmax()]
    log.info("best baseline classifiers for reference:\n%s",
             best_ref[["experiment", "model", "accuracy", "f1_weighted", "mcc"]]
             .round(4).to_string(index=False))

    print("\n" + "=" * 92)
    print("HARP vs BASELINES - next-day stress level, LOSO, identical cohort (n=%d, %d participants)"
          % (len(df), df["user_id"].nunique()))
    print("=" * 92)
    print(res.to_string(index=False))
    print("\nBest baseline classifiers from the main study (same folds):")
    print(best_ref[["experiment", "model", "accuracy", "f1_weighted", "mcc", "kappa"]]
          .round(4).to_string(index=False))

    # --- significance vs persistence and vs best baseline ------------------
    sig = []
    base = per_part["Persistence (phi=1)"]
    for label, scores in per_part.items():
        if label == "Persistence (phi=1)":
            continue
        keys = sorted(set(base) & set(scores))
        t = M.paired_test([base[k] for k in keys], [scores[k] for k in keys],
                          "persistence", label)
        t["comparison"] = "%s vs persistence" % label
        sig.append(t)
    sig = pd.DataFrame(sig).round(4)
    print("\n" + "-" * 92)
    print("PAIRED TESTS vs PERSISTENCE (per-participant accuracy, %d participants)"
          % len(base))
    print("-" * 92)
    print(sig[["comparison", "mean_a", "mean_b", "mean_diff", "wilcoxon_p",
               "cohens_d", "significant"]].to_string(index=False))

    save_table(res, "table15_harp_level_task")
    save_table(sig, "table16_harp_significance")

    # --- transition tasks --------------------------------------------------
    log.info("evaluating HARP on the transition tasks ...")
    trows = []
    delta = preds["HARP-full (multimodal)"] - df["self_stress"].values
    delta_sr = preds["HARP-full (self-report)"] - df["self_stress"].values
    tasks = ct.define_tasks(df)
    for tname, (d, y, desc) in tasks.items():
        pos = df.index.get_indexer(d.index)
        for label, score in (("HARP-full (multimodal)", delta[pos]),
                             ("HARP-full (self-report)", delta_sr[pos])):
            if len(np.unique(y)) < 2:
                continue
            s = score if tname != "recovery" else -score
            trows.append({"task": tname, "method": label, "n": len(y),
                          "base_rate": round(float(y.mean()), 4),
                          "auc": round(float(roc_auc_score(y, s)), 4),
                          "avg_precision": round(float(average_precision_score(y, s)), 4)})
    ttab = pd.DataFrame(trows)
    if len(ttab):
        print("\n" + "-" * 92)
        print("HARP ON THE TRANSITION TASKS (single continuous model, no retraining)")
        print("-" * 92)
        print(ttab.to_string(index=False))
        save_table(ttab, "table17_harp_transition_tasks")

    # --- shrinkage sensitivity --------------------------------------------
    log.info("kappa sensitivity ...")
    krows = []
    for km in (5.0, 10.0, 20.0):
        for kp in (10.0, 25.0, 50.0):
            p = loso_harp(df, SR, use_residual=False, kappa_mu=km, kappa_phi=kp)
            s = score_continuous(df, p, "kappa_mu=%.0f, kappa_phi=%.0f" % (km, kp))
            s.update({"kappa_mu": km, "kappa_phi": kp})
            krows.append(s)
    ktab = pd.DataFrame(krows).round(4)
    print("\n" + "-" * 92)
    print("SHRINKAGE SENSITIVITY (anchor only, no learned correction)")
    print("-" * 92)
    print(ktab[["kappa_mu", "kappa_phi", "accuracy", "f1_weighted", "mcc"]].to_string(index=False))
    save_table(ktab, "table18_harp_kappa_sensitivity")

    np.savez_compressed(MODEL_DIR / "harp_oof.npz",
                        **{k: v for k, v in preds.items()},
                        y_next=df["next_stress"].values,
                        user_id=df["user_id"].values)
    print("\nHARP_DONE")


if __name__ == "__main__":
    main()
