"""
Shared configuration, logging, plotting style and small helpers.

All randomness in this project is seeded from RANDOM_SEED (42) for reproducibility.
"""
from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TAB_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = OUTPUT_DIR / "models"
LOG_DIR = OUTPUT_DIR / "logs"


def ensure_dirs(*extra):
    """Create every output directory used by the pipeline."""
    for d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, OUTPUT_DIR,
              FIG_DIR, TAB_DIR, MODEL_DIR, LOG_DIR) + tuple(extra):
        Path(d).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """Pipeline configuration.

    The defaults encode the methodological decisions documented in the README.
    Each is a deliberate confirmation-or-deviation of the original spec and is
    justified inline.
    """

    # --- Task framing -------------------------------------------------------
    task: str = "classification"          # "classification" | "regression"
    horizon: int = 1                      # predict stress at day t+horizon
    # Next-day framing is REQUIRED to avoid target leakage: the self-report
    # feature group contains day-t stress, which *is* the day-t label. Only by
    # shifting the target to t+1 does Experiment 1 become a genuine prediction
    # problem rather than an identity mapping.
    strict_consecutive: bool = True       # only use (t, t+1) calendar-adjacent pairs

    # --- Target definition --------------------------------------------------
    target_scheme: str = "absolute"       # "absolute" | "personalized"
    # absolute    : Low 0-33, Medium 34-66, High 67-100 (comparable to prior work)
    # personalized: within-participant tertiles (removes scale-use bias; makes
    #               LOSO meaningful given mean stress ranges 12.1-89.2 across users)

    # --- Timezone handling --------------------------------------------------
    # Verified empirically against diurnal step / SpO2 profiles:
    #   * activity_level / oxygen / sleep / steps carry a "Z" suffix and are TRUE UTC
    #   * hrv.csv timestamps are naive LOCAL time (cluster 22:00-08:00, i.e. sleep)
    # Ignoring this shifts ~25% of each day's sensor data into the wrong day.
    hrv_is_local: bool = True
    sleep_evening_cutoff_hour: int = 18   # local onset >= 18:00 -> attribute to next morning

    # --- Sensor cleaning ----------------------------------------------------
    spo2_min: float = 70.0                # keep 70-100; the literal 95-100 spec drops 71% of
    spo2_max: float = 100.0               # readings (median 92.4) and is physiologically wrong
    spo2_sentinel: float = 50.0           # exactly-50.0 is a Fitbit failure sentinel (19.3%)
    drop_failed_stress: bool = True       # stress.csv CALCULATION_FAILED == true

    # --- Cohort / missingness ----------------------------------------------
    min_days_per_user: int = 7            # participants with fewer usable days are dropped
    ffill_limit: int = 3                  # forward-fill gaps of <=3 days, then user median
    add_missing_indicators: bool = True

    # --- Modelling ----------------------------------------------------------
    use_smote: bool = True                # applied to TRAINING FOLDS ONLY
    imbalance_threshold: float = 2.0      # majority:minority ratio that triggers SMOTE
    holdout_test_size: float = 0.2
    n_jobs: int = -1
    fast: bool = False                    # skip slowest sweeps

    seed: int = RANDOM_SEED

    def to_dict(self):
        return asdict(self)


CLASS_NAMES = ("Low", "Medium", "High")
ABS_BINS = (-0.001, 33.0, 66.0, 100.0)

# ---------------------------------------------------------------------------
# Modality bookkeeping
# ---------------------------------------------------------------------------
SELF_REPORT_PREFIXES = ("sr_", "cal_")   # self-report derived; calendar/academic context
WEARABLE_PREFIXES = ("hrv_", "slp_", "act_", "stp_", "oxy_", "fbs_")
CROSS_PREFIXES = ("x_",)

EXPERIMENTS = {
    "self_report": "Experiment 1: Self-Report only (Group A)",
    "wearable": "Experiment 2: Wearable / Physiological only (Group B)",
    "multimodal": "Experiment 3: Multimodal fusion (Group C = A + B + cross-modal)",
}
EXPERIMENT_ORDER = ["self_report", "wearable", "multimodal"]


def modality_of(feature):
    """Return the modality label of a feature column."""
    if feature.startswith(CROSS_PREFIXES):
        return "Cross-Modal"
    if feature.startswith(SELF_REPORT_PREFIXES):
        return "Self-Report"
    if feature.startswith(WEARABLE_PREFIXES):
        return "Wearable"
    return "Other"


def select_features(columns, experiment):
    """Select feature columns belonging to a given experiment.

    Group A = self-report + calendar. Group B = wearable sensors.
    Group C = A + B + cross-modal interactions.
    """
    cols = [c for c in columns if modality_of(c) != "Other"]
    if experiment == "self_report":
        return [c for c in cols if modality_of(c) == "Self-Report"]
    if experiment == "wearable":
        return [c for c in cols if modality_of(c) == "Wearable"]
    if experiment == "multimodal":
        return cols
    raise ValueError("Unknown experiment: %r" % (experiment,))


# ---------------------------------------------------------------------------
# Logging / seeding / plot style
# ---------------------------------------------------------------------------
def setup_logging(level=logging.INFO, logfile="pipeline.log"):
    """Configure root logging to console and (optionally) a file."""
    ensure_dirs()
    handlers = [logging.StreamHandler()]
    if logfile:
        handlers.append(logging.FileHandler(LOG_DIR / logfile, mode="w", encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)-16s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    for noisy in ("matplotlib", "PIL", "shap", "numba", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger("ssaqs")


def set_seed(seed=RANDOM_SEED):
    """Seed every RNG the pipeline touches."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# Consistent publication palette used by every figure in the project.
#
# Modality / experiment hues are CATEGORICAL (identity) and are validated
# colourblind-safe: worst adjacent pair dE 28.2 (protanopia), 22.6 (tritanopia),
# 33.1 (normal vision) in OKLab x100 - well above the dE >= 8 CVD threshold.
# Orange sits below 3:1 contrast on white, so every figure using it also carries
# a legend plus direct value labels (never colour alone).
PALETTE = {
    "Self-Report": "#4C72B0",   # blue
    "Wearable": "#E69F00",      # orange
    "Cross-Modal": "#8B5FBF",   # purple
    "Other": "#8C8C8C",
}
# Stress class is ORDERED (Low < Medium < High), so it uses a single-hue
# sequential ramp with monotonically decreasing lightness, not categorical hues.
CLASS_PALETTE = {"Low": "#FDD0A2", "Medium": "#FD8D3C", "High": "#D94801"}
EXP_PALETTE = {"self_report": "#4C72B0", "wearable": "#E69F00", "multimodal": "#8B5FBF"}
EXP_LABEL = {
    "self_report": "Exp 1: Self-Report",
    "wearable": "Exp 2: Wearable",
    "multimodal": "Exp 3: Multimodal",
}
MODEL_ORDER = ["LogisticRegression", "RandomForest", "XGBoost", "SVM-RBF", "LightGBM", "MLP"]


def set_plot_style():
    """Apply the shared publication style (fontsize >= 12, 300 DPI on save)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig, name, tight=True):
    """Save a figure to outputs/figures as both 300-DPI PNG and vector PDF."""
    ensure_dirs()
    if tight:
        try:
            fig.tight_layout()
        except Exception:
            pass
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / (name + "." + ext), dpi=300, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    logging.getLogger("ssaqs.viz").info("figure saved: %s.{png,pdf}", name)


def save_table(df, name, index=False):
    """Save a table to outputs/tables as CSV."""
    ensure_dirs()
    df.to_csv(TAB_DIR / (name + ".csv"), index=index)
    logging.getLogger("ssaqs.tables").info("table saved: %s.csv  (%d rows)", name, len(df))
