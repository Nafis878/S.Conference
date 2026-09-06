"""
How much does the field's standard evaluation protocol inflate reported accuracy?

MOTIVATION
----------
A systematic review of wearable AI for student stress detection (Abd-Alrazaq et
al., JMIR 2024; 19 studies, 37 accuracy estimates) reports a pooled accuracy of
0.856. Two features of that literature matter here:

  * validation was k-fold cross-validation in 58% of studies and a random
    train/test split in a further 32% - roughly nine in ten studies therefore
    allowed the SAME participant to appear in both training and test data;
  * the review records no baseline comparison of any kind - no majority-class,
    naive, persistence, or chance-level reference.

If participant-mixing inflates accuracy, then the field's headline numbers may
measure the recoverability of participant identity rather than the predictability
of stress. That is an empirical question, and this script answers it on the SSAQS
data by running the identical models and features under four protocols:

  RANDOM K-FOLD        rows shuffled; a participant's days land in both splits
  RANDOM 80/20 SPLIT   the same leak, in the other common form
  WITHIN-SUBJECT       train and test on the same participant (upper bound of leakage)
  LOSO                 subject-wise; the honest estimate

The gap between the first three and the last is the inflation attributable to the
protocol alone - same data, same features, same models, same seed.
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
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import (KFold, LeaveOneGroupOut, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import data_loader as dl
import feature_engineering as fe
from utils import (ABS_BINS, CLASS_NAMES, Config, PALETTE, save_fig, save_table,
                   select_features, set_plot_style, set_seed, setup_logging)

log = logging.getLogger("ssaqs.audit")
SEED = 42


def pipe(kind):
    if kind == "LogisticRegression":
        m = LogisticRegression(penalty="l2", C=1.0, max_iter=3000, random_state=SEED)
    else:
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                   random_state=SEED, n_jobs=-1)
    return Pipeline([("s", StandardScaler()), ("m", m)])


def score(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "mcc": matthews_corrcoef(y_true, y_pred)}


def run_protocol(X, y, groups, protocol, kind, seed=SEED):
    """Evaluate one model under one evaluation protocol."""
    n = len(y)
    pred = np.empty(n, dtype=object)

    if protocol == "LOSO (subject-wise)":
        splits = list(LeaveOneGroupOut().split(X, y, groups))
    elif protocol == "Random 10-fold":
        splits = list(StratifiedKFold(n_splits=10, shuffle=True,
                                      random_state=seed).split(X, y))
    elif protocol == "Random 5-fold":
        splits = list(StratifiedKFold(n_splits=5, shuffle=True,
                                      random_state=seed).split(X, y))
    elif protocol == "Random 80/20 split":
        tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=seed,
                                  stratify=y)
        splits = [(tr, te)]
    elif protocol == "Within-subject":
        # Train and test inside each participant separately: the ceiling that
        # pure participant-identity memorisation could reach.
        splits = []
        for u in np.unique(groups):
            idx = np.where(groups == u)[0]
            if len(idx) < 20 or len(np.unique(y[idx])) < 2:
                continue
            try:
                tr, te = train_test_split(idx, test_size=0.3, random_state=seed,
                                          stratify=y[idx])
            except ValueError:
                tr, te = train_test_split(idx, test_size=0.3, random_state=seed)
            splits.append((tr, te))
    else:
        raise ValueError(protocol)

    covered = np.zeros(n, dtype=bool)
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            pred[te] = pd.Series(y[tr]).mode().iloc[0]
            covered[te] = True
            continue
        m = pipe(kind)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        covered[te] = True
    return score(y[covered], pred[covered]), int(covered.sum())


def main():
    setup_logging(logfile="protocol_audit.log")
    set_seed(SEED)
    set_plot_style()
    cfg = Config()

    df, fc = fe.build_features(dl.make_targets(dl.build_dataset(cfg), cfg), cfg,
                               save=False)
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    groups = df["user_id"].values
    y = df["target"].astype(object).values

    protocols = ["Within-subject", "Random 10-fold", "Random 5-fold",
                 "Random 80/20 split", "LOSO (subject-wise)"]
    rows = []
    for gname in ("self_report", "multimodal"):
        feats = select_features(fc, gname)
        X = df[feats].values
        for kind in ("RandomForest", "LogisticRegression"):
            for p in protocols:
                s, cov = run_protocol(X, y, groups, p, kind)
                rows.append({"features": gname, "model": kind, "protocol": p,
                             "n_scored": cov, **{k: round(v, 4) for k, v in s.items()}})
                log.info("%-12s %-19s %-20s acc=%.4f f1=%.4f mcc=%.4f",
                         gname, kind, p, s["accuracy"], s["f1_weighted"], s["mcc"])

    res = pd.DataFrame(rows)

    # Inflation attributable purely to the protocol
    infl = []
    for (g, k), sub in res.groupby(["features", "model"]):
        honest = sub[sub["protocol"] == "LOSO (subject-wise)"].iloc[0]
        for _, r in sub.iterrows():
            if r["protocol"] == "LOSO (subject-wise)":
                continue
            infl.append({"features": g, "model": k, "protocol": r["protocol"],
                         "accuracy": r["accuracy"], "loso_accuracy": honest["accuracy"],
                         "inflation_pp": round(100 * (r["accuracy"] - honest["accuracy"]), 2),
                         "mcc": r["mcc"], "loso_mcc": honest["mcc"],
                         "mcc_inflation": round(r["mcc"] - honest["mcc"], 4)})
    inf = pd.DataFrame(infl)

    # Persistence reference, protocol-independent
    pers = pd.cut(df["self_stress"], bins=list(ABS_BINS),
                  labels=list(CLASS_NAMES)).astype(object).values
    ps = score(y, pers)
    log.info("persistence baseline (protocol-independent): acc=%.4f mcc=%.4f",
             ps["accuracy"], ps["mcc"])

    save_table(res, "table36_protocol_comparison")
    save_table(inf, "table37_protocol_inflation")
    save_table(pd.DataFrame([{"baseline": "Persistence", **{k: round(v, 4)
                                                            for k, v in ps.items()}}]),
               "table38_persistence_reference")

    # ---- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt
    sub = res[(res["features"] == "multimodal") & (res["model"] == "RandomForest")]
    order = ["Within-subject", "Random 5-fold", "Random 10-fold",
             "Random 80/20 split", "LOSO (subject-wise)"]
    sub = sub.set_index("protocol").loc[[o for o in order if o in set(sub["protocol"])]]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    colours = ["#B3261E" if p != "LOSO (subject-wise)" else "#2E7D32"
               for p in sub.index]
    bars = ax.bar(range(len(sub)), sub["accuracy"], color=colours,
                  edgecolor="white", linewidth=1.2)
    for b, v in zip(bars, sub["accuracy"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, "%.3f" % v, ha="center",
                fontsize=11, color="#222222")
    ax.axhline(ps["accuracy"], color="#8C1D40", ls="--", lw=2,
               label="Persistence baseline (%.3f)" % ps["accuracy"])
    ax.axhspan(0.698, 0.934, color="#FFC107", alpha=0.16,
               label="Published pooled accuracy, 95% CI (Abd-Alrazaq 2024)")
    ax.axhline(0.856, color="#F57C00", ls=":", lw=2,
               label="Published pooled accuracy (0.856)")
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub.index, rotation=15, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title("Same data, same model, same features - only the evaluation protocol changes\n"
                 "~90% of published studies use one of the red protocols")
    ax.legend(frameon=False, fontsize=10, loc="lower left")
    save_fig(fig, "fig32_protocol_inflation")

    print("\n=== PROTOCOL COMPARISON (identical data, features, models, seed) ===")
    print(res.to_string(index=False))
    print("\n=== INFLATION ATTRIBUTABLE TO PROTOCOL ALONE ===")
    print(inf.to_string(index=False))
    print("\nPersistence baseline: acc=%.4f  f1=%.4f  mcc=%.4f"
          % (ps["accuracy"], ps["f1_weighted"], ps["mcc"]))
    print("\nAUDIT_DONE")


if __name__ == "__main__":
    main()
