"""
Mechanism, not just measurement: why wearables cannot help, and how the field's
protocol manufactures apparent skill from participant identity.

Produces three results:

  A  PREDICTABILITY BUDGET   how much of daily stress variance is fixed by
                             identity, how much by persistence, and how much is
                             left for any sensor to explain.
  B  IDENTITY-LEAKAGE DEMO   synthetic features generated independently of the
                             outcome, scored under the field's protocol and under
                             subject-wise evaluation. Any gap is pure artifact.
  C  DIAGNOSTIC REPORT       the reusable check, run on both real cohorts.
"""
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import data_loader as dl
import feature_engineering as fe
import predictability as P
from utils import (ABS_BINS, CLASS_NAMES, Config, PALETTE, save_fig, save_table,
                   select_features, set_plot_style, set_seed, setup_logging)

log = logging.getLogger("ssaqs.novelty")
SEED = 42


def main():
    setup_logging(logfile="novelty.log")
    set_seed(SEED)
    set_plot_style()
    cfg = Config()

    df, fc = fe.build_features(dl.make_targets(dl.build_dataset(cfg), cfg), cfg,
                               save=False)
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)

    # ---------------- A: predictability budget ----------------------------
    log.info("=" * 72)
    log.info("A. PREDICTABILITY BUDGET")
    log.info("=" * 72)
    vc = P.variance_components(df, "self_stress", "user_id")
    budget = P.predictability_budget(vc)
    log.info("ICC=%.3f  median AR(1) phi=%.3f", vc["icc"], vc["median_ar1_phi"])
    save_table(pd.DataFrame([vc]).round(4), "table48_variance_components")
    save_table(budget, "table49_predictability_budget")
    print("\n=== A. PREDICTABILITY BUDGET (SSAQS) ===")
    print(budget.to_string(index=False))

    # ---------------- B: identity-leakage demonstration -------------------
    log.info("=" * 72)
    log.info("B. IDENTITY-LEAKAGE: synthetic features with ZERO outcome relationship")
    log.info("=" * 72)
    # Binary high-stress target, matching the spike threshold used elsewhere.
    d = df.copy()
    d["target_binary"] = (d["next_stress"] >= 67).astype(int)
    null_res = P.null_identity_experiment(d, "target_binary", "user_id",
                                          n_features=20, n_repeats=5, seed=SEED)
    summ = (null_res.groupby("protocol")[["accuracy", "mcc", "auc"]]
            .agg(["mean", "std"]).round(4))
    summ.columns = ["%s_%s" % c for c in summ.columns]
    summ = summ.reset_index()
    save_table(null_res.round(4), "table50_identity_leakage_runs")
    save_table(summ, "table51_identity_leakage_summary")
    print("\n=== B. IDENTITY-LEAKAGE (features carry identity ONLY) ===")
    print(summ.to_string(index=False))
    kf = summ[summ["protocol"].str.startswith("Random")].iloc[0]
    lo = summ[summ["protocol"].str.startswith("LOSO")].iloc[0]
    print("\n  Spurious AUC manufactured by the k-fold protocol: %+.3f"
          % (kf["auc_mean"] - lo["auc_mean"]))
    print("  These features were generated WITHOUT reference to any stress value,")
    print("  so the true AUC is 0.500 by construction. Everything above that under")
    print("  the k-fold protocol is participant identity being read back.")

    # Same demonstration using the REAL wearable features, with days shuffled
    # within each participant: person-level structure preserved, any day-level
    # link destroyed.
    log.info("running the shuffled-real-features control ...")
    WE = select_features(fc, "wearable")
    rng = np.random.default_rng(SEED)
    dshuf = d.copy()
    for _, idx in d.groupby("user_id").groups.items():
        pos = d.index.get_indexer(idx)
        perm = rng.permutation(pos)
        dshuf.loc[d.index[pos], WE] = d.loc[d.index[perm], WE].values
    shuf = P.evaluate_protocols(dshuf[WE].values,
                                dshuf["target_binary"].astype(int).values,
                                dshuf["user_id"].values, seed=SEED)
    shuf_t = pd.DataFrame([{"protocol": k, **v} for k, v in shuf.items()]).round(4)
    save_table(shuf_t, "table52_shuffled_wearable_control")
    print("\n=== B2. REAL wearable features, days shuffled within participant ===")
    print(shuf_t.to_string(index=False))

    # ---------------- C: the reusable diagnostic --------------------------
    log.info("=" * 72)
    log.info("C. DIAGNOSTIC REPORT")
    log.info("=" * 72)
    rep, _ = P.persistence_report(df, "self_stress", "user_id", "date",
                                  bins=ABS_BINS, class_names=CLASS_NAMES)
    n_pos = int((df["next_stress"] >= 67).sum())
    n_neg = len(df) - n_pos
    rep["minimum_detectable_auc_gain"] = P.minimum_detectable_auc(n_pos, n_neg)
    diag = pd.DataFrame([rep])
    save_table(diag.round(4), "table53_diagnostic_report_ssaqs")
    print("\n=== C. DIAGNOSTIC REPORT (SSAQS) ===")
    for k, v in rep.items():
        print("  %-32s %s" % (k, round(v, 4) if isinstance(v, float) else v))

    # ---------------- figure ----------------------------------------------
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    ax = axes[0]
    vals = budget["share_pct"].values
    labs = ["Between-person\n(who you are)", "Autocorrelation\n(persistence)",
            "Unexplained\nday-to-day"]
    cols = ["#B3261E", "#8C1D40", PALETTE["Self-Report"]]
    bars = ax.bar(labs, vals, color=cols, edgecolor="white", linewidth=1.4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, "%.1f%%" % v, ha="center",
                fontsize=12, color="#222222")
    ax.set_ylabel("Share of daily stress variance (%)")
    ax.set_title("The predictability budget\nOnly the blue bar is available to any wearable")
    ax.set_ylim(0, max(vals) * 1.25)

    ax = axes[1]
    x = np.arange(2)
    kfa, loa = kf["auc_mean"], lo["auc_mean"]
    bars = ax.bar(["Random 10-fold\n(field standard)", "LOSO\n(subject-wise)"],
                  [kfa, loa], color=["#B3261E", "#2E7D32"],
                  yerr=[kf["auc_std"], lo["auc_std"]], capsize=6,
                  edgecolor="white", linewidth=1.4)
    for b, v in zip(bars, [kfa, loa]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, "%.3f" % v, ha="center",
                fontsize=12, color="#222222")
    ax.axhline(0.5, color="#444444", ls="--", lw=2,
               label="True AUC = 0.500 (by construction)")
    ax.set_ylabel("AUC on features with ZERO true signal")
    ax.set_ylim(0.4, max(0.75, kfa * 1.15))
    ax.set_title("Identity leakage\nFeatures generated independently of the outcome")
    ax.legend(frameon=False, fontsize=10)
    fig.suptitle("Why wearables cannot help, and how the standard protocol invents signal",
                 y=1.03, fontsize=14)
    save_fig(fig, "fig33_predictability_and_leakage")

    print("\nNOVELTY_DONE")


if __name__ == "__main__":
    main()
