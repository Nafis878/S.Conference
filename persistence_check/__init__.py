"""
persistence-check: naive-baseline and identity-leakage diagnostics for wearable
affect prediction.

Run this on your data BEFORE claiming a model works.

Two failure modes dominate this literature, and both are invisible in a bare
accuracy figure:

1. NO BASELINE. Daily affect is autocorrelated, so "tomorrow = today" is a
   strong predictor that needs no model at all. In a two-cohort re-evaluation it
   matched or beat every one of six tuned classifiers. A systematic review of 19
   wearable stress studies reporting a pooled accuracy of 0.856 contained no
   naive baseline of any kind.

2. PARTICIPANT-MIXING VALIDATION. Wearable features are strongly person-specific
   (resting heart rate, habitual step count, sleep duration), so under k-fold or
   a random split they act as a participant fingerprint. A model can infer which
   person a row belongs to and inherit the between-person share of the outcome
   variance without any relationship to the outcome's daily dynamics. On features
   generated with provably zero signal, this manufactured up to +0.27 AUC.

Typical use::

    from persistence_check import persistence_report, identity_leakage_check

    report = persistence_report(df, value_col="stress", group_col="pid",
                                time_col="date", bins=(-0.001, 33, 66, 100))
    print(report)

    leak = identity_leakage_check(X, y, groups)
    print(leak)
"""
from .core import (identity_leakage_check, minimum_detectable_auc,
                   persistence_report, predictability_budget,
                   variance_components)

__version__ = "1.0.0"
__all__ = [
    "persistence_report",
    "identity_leakage_check",
    "variance_components",
    "predictability_budget",
    "minimum_detectable_auc",
]
