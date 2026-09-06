"""
A task taxonomy for wearable stress research, and why protocol error matters
only for some of its tasks.

THE PROBLEM WITH POOLING
------------------------
Meta-analyses in this area pool accuracy across studies that are attempting
fundamentally different problems:

  A  ACUTE LABORATORY DETECTION      a stressor is induced (e.g. the Trier Social
                                     Stress Test) and the model classifies stress
                                     vs. baseline from time-locked physiology.
                                     The effect is large and real.
  B  SAME-MOMENT IN-THE-WILD         classify concurrent self-reported stress from
     DETECTION                       physiology recorded at the same time.
  C  NEXT-DAY IN-THE-WILD            forecast tomorrow's self-reported affect from
     FORECASTING                     today's signals. The present work.

WESAD, the canonical task-A benchmark, reports ~93% under BOTH subject-wise and
10-fold validation - the protocol choice barely matters there. That is not a
counterexample to this paper's argument; it is a prediction of it. Where a true
effect is large, both protocols recover it and identity leakage is a rounding
error. Where the true effect is near zero - task C - leakage is the entire signal.

This script demonstrates that relationship by simulation: holding the
participant structure fixed at the ICC measured in the real cohort, the true
effect size is swept from zero upward and the k-fold-minus-LOSO gap is measured
at each level. Every claim in this project is scoped to task C, and the taxonomy
makes explicit which published results it does and does not speak to.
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import PALETTE, save_fig, save_table, set_plot_style, set_seed, setup_logging

log = logging.getLogger("ssaqs.taxonomy")
SEED = 42


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate_cohort(n_participants, n_days, effect, icc, n_features=12,
                    base_rate=0.30, rng=None):
    """Generate a cohort where the TRUE feature-outcome effect size is known.

    Two person-level structures are required for the leakage mechanism to exist
    at all, and both are present in the real cohorts:

      1. features carry a participant-specific intercept (resting heart rate,
         habitual step count) - so features identify the person;
      2. the OUTCOME carries a participant-specific base rate (some students are
         simply more stressed than others; measured ICC = 0.319) - so knowing the
         person is informative about the outcome.

    Only (1) was modelled in an earlier version of this function, which produced
    near-zero inflation at every effect size: identity was learnable but useless,
    because every simulated participant had the same outcome rate. Leakage needs
    the chain features -> identity -> outcome, so the per-participant base rate
    is drawn to reproduce the measured outcome ICC.

    On top of that structure the outcome shifts the features by `effect` standard
    deviations. `effect = 0` means the features carry identity and nothing else.
    """
    rng = rng or np.random.default_rng(SEED)
    # var_person / (var_person + var_noise) = icc, with var_noise fixed at 1
    var_person = icc / (1 - icc) if icc < 1 else 10.0
    sd_person = np.sqrt(var_person)

    # Per-participant outcome propensity on the logit scale, scaled so the
    # between-person share of outcome variance approximates `icc`.
    logit_sd = np.sqrt(icc / max(1e-9, 1 - icc)) * 1.8
    base_logit = np.log(base_rate / (1 - base_rate))

    users, X, y = [], [], []
    for u in range(n_participants):
        person = rng.normal(0, sd_person, n_features)
        p_u = 1.0 / (1.0 + np.exp(-(base_logit + rng.normal(0, logit_sd))))
        p_u = float(np.clip(p_u, 0.05, 0.95))
        yy = (rng.random(n_days) < p_u).astype(int)
        xx = person[None, :] + rng.normal(0, 1.0, (n_days, n_features))
        xx = xx + effect * yy[:, None]        # the only true signal
        users.append(np.full(n_days, u))
        X.append(xx)
        y.append(yy)
    return (np.vstack(X), np.concatenate(y), np.concatenate(users))


def score_protocols(X, y, groups, seed=SEED):
    """AUC under participant-mixing k-fold and under subject-wise LOSO."""
    def model():
        return Pipeline([("s", StandardScaler()),
                         ("m", RandomForestClassifier(n_estimators=150,
                                                      min_samples_leaf=3,
                                                      random_state=seed, n_jobs=-1))])
    out = {}
    for name, splits in (
            ("kfold", list(StratifiedKFold(10, shuffle=True,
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
        out[name] = roc_auc_score(y, p)
    return out


def main():
    setup_logging(logfile="taxonomy.log")
    set_seed(SEED)
    set_plot_style()

    # ---------------- taxonomy table --------------------------------------
    tax = pd.DataFrame([
        {"task": "A. Acute laboratory detection",
         "question": "Is the participant stressed right now, under an induced stressor?",
         "typical_protocol": "Lab session, TSST or similar",
         "true_effect_size": "Large (induced, time-locked)",
         "example_benchmark": "WESAD: ~93% under BOTH 10-fold and subject-wise",
         "protocol_inflation_risk": "Low - the real effect dominates",
         "does_this_paper_speak_to_it": "NO"},
        {"task": "B. Same-moment in-the-wild detection",
         "question": "Does concurrent physiology track concurrent self-report?",
         "typical_protocol": "Free-living, EMA at the moment of measurement",
         "true_effect_size": "Small to moderate, confounded by context",
         "example_benchmark": "Mixed results across the literature",
         "protocol_inflation_risk": "Moderate",
         "does_this_paper_speak_to_it": "PARTIALLY"},
        {"task": "C. Next-day in-the-wild forecasting",
         "question": "Do today's signals forecast tomorrow's self-reported affect?",
         "typical_protocol": "Free-living, daily self-report, next-day target",
         "true_effect_size": "Near zero for wearable features (this work)",
         "example_benchmark": "SSAQS + LifeSnaps, this work",
         "protocol_inflation_risk": "SEVERE - leakage can exceed the true signal",
         "does_this_paper_speak_to_it": "YES - all claims are scoped here"},
    ])
    save_table(tax, "table56_task_taxonomy")
    log.info("taxonomy written")

    # ---------------- inflation vs true effect size -----------------------
    log.info("simulating protocol inflation across true effect sizes ...")
    icc = 0.319                       # measured in the SSAQS cohort
    rows = []
    effects = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    for eff in effects:
        for rep in range(3):
            rng = np.random.default_rng(SEED + rep)
            X, y, g = simulate_cohort(30, 70, eff, icc, rng=rng)
            s = score_protocols(X, y, g, seed=SEED + rep)
            rows.append({"true_effect_sd": eff, "repeat": rep,
                         "auc_kfold": s["kfold"], "auc_loso": s["loso"],
                         "inflation": s["kfold"] - s["loso"]})
        m = pd.DataFrame(rows)
        m = m[m["true_effect_sd"] == eff]
        log.info("  effect=%.2f  kfold=%.3f  loso=%.3f  inflation=%+.3f",
                 eff, m["auc_kfold"].mean(), m["auc_loso"].mean(),
                 m["inflation"].mean())

    sim = pd.DataFrame(rows)
    agg = (sim.groupby("true_effect_sd")
              .agg(auc_kfold=("auc_kfold", "mean"), auc_loso=("auc_loso", "mean"),
                   inflation=("inflation", "mean"),
                   inflation_sd=("inflation", "std")).reset_index().round(4))
    # Share of the k-fold result that is NOT real signal
    agg["pct_of_kfold_gain_that_is_spurious"] = (
        100 * agg["inflation"] / (agg["auc_kfold"] - 0.5).clip(lower=1e-9)).round(1)
    save_table(sim.round(4), "table57_inflation_simulation_runs")
    save_table(agg, "table58_inflation_vs_effect_size")

    print("\n=== TASK TAXONOMY ===")
    print(tax[["task", "true_effect_size", "protocol_inflation_risk",
               "does_this_paper_speak_to_it"]].to_string(index=False))
    print("\n=== PROTOCOL INFLATION vs TRUE EFFECT SIZE (ICC fixed at 0.319) ===")
    print(agg.to_string(index=False))

    # ---------------- figure ----------------------------------------------
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    ax = axes[0]
    ax.plot(agg["true_effect_sd"], agg["auc_kfold"], "o-", lw=2.2, ms=7,
            color="#B3261E", label="Random 10-fold (field standard)")
    ax.plot(agg["true_effect_sd"], agg["auc_loso"], "o-", lw=2.2, ms=7,
            color="#2E7D32", label="LOSO (subject-wise) = true skill")
    ax.fill_between(agg["true_effect_sd"], agg["auc_loso"], agg["auc_kfold"],
                    color="#B3261E", alpha=0.15, label="Spurious (identity leakage)")
    ax.axhline(0.5, color="#444444", ls=":", lw=1.5)
    ax.set_xlabel("True effect size (SD shift in features)")
    ax.set_ylabel("AUC")
    ax.set_title("The two protocols agree only when the effect is large")
    ax.legend(frameon=False, fontsize=10, loc="lower right")

    ax = axes[1]
    ax.plot(agg["true_effect_sd"], agg["pct_of_kfold_gain_that_is_spurious"],
            "o-", lw=2.4, ms=8, color="#8C1D40")
    ax.axhline(50, color="#999999", ls="--", lw=1.4, label="half the result is artifact")
    ax.set_xlabel("True effect size (SD shift in features)")
    ax.set_ylabel("% of the k-fold result that is spurious")
    ax.set_ylim(0, 105)
    ax.set_title("Protocol error scales inversely with true effect size")
    # Annotate the task regions
    ax.axvspan(0.0, 0.35, color="#B3261E", alpha=0.10)
    ax.text(0.06, 12, "Task C\n(this work)\nweak effect", fontsize=10, color="#B3261E")
    ax.axvspan(1.5, 3.0, color="#2E7D32", alpha=0.10)
    ax.text(1.85, 70, "Task A\n(WESAD)\nstrong effect", fontsize=10, color="#2E7D32")
    ax.legend(frameon=False, fontsize=10)

    fig.suptitle("Why WESAD is fine and next-day forecasting is not", y=1.03,
                 fontsize=14)
    save_fig(fig, "fig34_inflation_vs_effect_size")
    print("\nTAXONOMY_DONE")


if __name__ == "__main__":
    main()
