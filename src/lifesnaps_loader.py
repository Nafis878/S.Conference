"""
LifeSnaps loader for external validation.

LifeSnaps (Yfantidou et al., Scientific Data 2022; Zenodo 7229547) is an
independent Fitbit Sense cohort: 71 participants, Apr 2021 - Jan 2022, with daily
ecological momentary assessments alongside continuous physiology. It is used here
to test whether the two central SSAQS claims replicate:

    C1  a parameter-free persistence rule matches or beats tuned classifiers on
        next-day self-reported affect;
    C2  adding wearable features degrades rather than improves prediction.

TWO SCHEMA HAZARDS, both handled explicitly
-------------------------------------------
1. ``stress_score`` in this dataset is **Fitbit's own device-computed stress
   management score** (0-94, mean 64.2), NOT a self-report. Treating it as the
   target - which any generic "find a column called stress" heuristic would do -
   would place a wearable-derived signal in the self-report arm and invert the
   whole result. It is therefore mapped firmly into the WEARABLE group, and the
   target is drawn only from the SEMA affect items.

2. The SEMA affect items are **binary** (0/1), not a 0-100 scale. LifeSnaps
   therefore cannot reproduce the SSAQS three-class level task. What it can do -
   and what is tested here - is the binary next-day question, which is a genuinely
   independent operationalisation of the same construct. A claim that survives a
   change of both cohort and measurement instrument is stronger than one that
   survives only a change of cohort.

The loader returns the SSAQS column contract (``user_id``, ``date``, prefixed
feature columns) so the identical modelling code runs on both datasets.
"""
from __future__ import annotations

import io
import logging
import zipfile

import numpy as np
import pandas as pd

log = logging.getLogger("ssaqs.lifesnaps")

DAILY_MEMBER = "rais_anonymized/csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv"

# Self-reported affect (SEMA). TENSE/ANXIOUS is the closest analogue of the SSAQS
# stress/anxiety items and is the primary target.
AFFECT_ITEMS = ["TENSE/ANXIOUS", "SAD", "TIRED", "ALERT", "HAPPY", "NEUTRAL",
                "RESTED/RELAXED"]
PRIMARY_TARGET = "TENSE/ANXIOUS"

# Self-reported context (location / activity), analogous to the SSAQS calendar group.
CONTEXT_ITEMS = ["ENTERTAINMENT", "GYM", "HOME", "HOME_OFFICE", "OTHER",
                 "OUTDOORS", "TRANSIT", "WORK/SCHOOL"]

# Device-derived physiology, mapped onto the SSAQS modality prefixes.
# NOTE stress_score, sleep_points_percentage, exertion_points_percentage and
# responsiveness_points_percentage are all Fitbit-computed, hence fbs_.
WEARABLE_COLS = {
    "hrv_": ["rmssd", "nremhr", "full_sleep_breathing_rate", "resting_hr", "bpm",
             "nightly_temperature", "daily_temperature_variation"],
    "slp_": ["sleep_duration", "minutesToFallAsleep", "minutesAsleep",
             "minutesAwake", "minutesAfterWakeup", "sleep_efficiency",
             "sleep_deep_ratio", "sleep_wake_ratio", "sleep_light_ratio",
             "sleep_rem_ratio"],
    "stp_": ["steps", "distance"],
    "act_": ["lightly_active_minutes", "moderately_active_minutes",
             "very_active_minutes", "sedentary_minutes", "calories",
             "filteredDemographicVO2Max", "minutes_in_default_zone_1",
             "minutes_below_default_zone_1", "minutes_in_default_zone_2",
             "minutes_in_default_zone_3"],
    "oxy_": ["spo2"],
    "fbs_": ["stress_score", "sleep_points_percentage",
             "exertion_points_percentage", "responsiveness_points_percentage",
             "scl_avg"],
}


def load_daily(zip_path):
    """Read the daily Fitbit + SEMA table out of the archive."""
    z = zipfile.ZipFile(zip_path)
    df = pd.read_csv(io.BytesIO(z.read(DAILY_MEMBER)), low_memory=False)
    log.info("LifeSnaps daily table: %d rows x %d columns", *df.shape)
    return df


def build_cohort(df, target=PRIMARY_TARGET, min_days=10):
    """Map LifeSnaps onto the SSAQS contract, restricted to days with a SEMA response.

    Returns ``(frame, self_report_cols, wearable_cols, report)``.
    """
    df = df.copy()
    df["_uid"] = df["id"].astype("category").cat.codes
    df["_date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["_date"])
    df = df[pd.to_numeric(df[target], errors="coerce").notna()]

    out = pd.DataFrame({
        "user_id": df["_uid"].values,
        "date": df["_date"].values,
        "self_affect": pd.to_numeric(df[target], errors="coerce").values,
    })

    # --- Group A: self-reported affect + context --------------------------
    sr_cols = []
    for c in AFFECT_ITEMS:
        if c in df.columns:
            name = "sr_" + c.replace("/", "_").lower()
            out[name] = pd.to_numeric(df[c], errors="coerce").values
            sr_cols.append(name)
    for c in CONTEXT_ITEMS:
        if c in df.columns:
            name = "cal_" + c.replace("/", "_").lower()
            out[name] = pd.to_numeric(df[c], errors="coerce").values
            sr_cols.append(name)

    # --- Group B: device physiology ---------------------------------------
    wear_cols = []
    for pre, cols in WEARABLE_COLS.items():
        for c in cols:
            if c in df.columns:
                s = pd.to_numeric(df[c], errors="coerce")
                if s.notna().sum() > 0.02 * len(df):
                    name = pre + c.lower()
                    out[name] = s.values
                    wear_cols.append(name)

    out = (out.sort_values(["user_id", "date"])
              .drop_duplicates(["user_id", "date"], keep="first")
              .reset_index(drop=True))
    counts = out.groupby("user_id").size()
    out = out[out["user_id"].isin(counts[counts >= min_days].index)].reset_index(drop=True)

    report = {"target": target, "n_rows": len(out),
              "n_participants": int(out["user_id"].nunique()),
              "positive_rate": round(float(out["self_affect"].mean()), 4),
              "n_self_report_features": len(sr_cols),
              "n_wearable_features": len(wear_cols),
              "date_range": "%s to %s" % (out["date"].min().date(),
                                          out["date"].max().date())}
    log.info("LifeSnaps cohort: %d participant-days, %d participants, "
             "positive rate %.3f", len(out), out["user_id"].nunique(),
             out["self_affect"].mean())
    log.info("features: self-report=%d wearable=%d", len(sr_cols), len(wear_cols))
    return out, sr_cols, wear_cols, report


def add_dynamics(df, sr_cols):
    """Causal past-only dynamics on the affect series, mirroring the SSAQS build."""
    df = df.sort_values(["user_id", "date"]).copy()
    g = df.groupby("user_id")["self_affect"]
    new = []
    for w in (3, 7):
        c = "sr_affect_roll%d_mean" % w
        df[c] = g.transform(lambda s: s.rolling(w, min_periods=2).mean())
        new.append(c)
    df["sr_affect_delta"] = g.diff(); new.append("sr_affect_delta")
    exp_mean = g.transform(lambda s: s.expanding(min_periods=3).mean())
    df["sr_affect_dev_own"] = df["self_affect"] - exp_mean; new.append("sr_affect_dev_own")
    df["sr_affect_expmean"] = exp_mean; new.append("sr_affect_expmean")
    dt = pd.to_datetime(df["date"])
    df["cal_dow"] = dt.dt.dayofweek
    df["cal_is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    new += ["cal_dow", "cal_is_weekend"]
    return df, sr_cols + new


def make_next_day(df, strict=True):
    """Next-day target, keeping only calendar-adjacent pairs (as in SSAQS)."""
    df = df.sort_values(["user_id", "date"]).copy()
    g = df.groupby("user_id")
    df["next_affect"] = g["self_affect"].shift(-1)
    gap = (g["date"].shift(-1) - df["date"]).dt.days
    df = df[(gap == 1) if strict else gap.notna()]
    return df.dropna(subset=["next_affect"]).reset_index(drop=True)


def impute(df, feature_cols, ffill_limit=3):
    """Within-participant imputation with per-family missingness indicators."""
    df = df.sort_values(["user_id", "date"]).copy()
    num = [c for c in feature_cols if c in df.columns]
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    for pre in ("hrv_", "slp_", "act_", "stp_", "oxy_", "fbs_"):
        probe = [c for c in num if c.startswith(pre)]
        if probe:
            flag = "%smissing" % pre
            df[flag] = df[probe[0]].isna().astype(int)
            num.append(flag)
    df[num] = df.groupby("user_id")[num].transform(lambda s: s.ffill(limit=ffill_limit))
    df[num] = df.groupby("user_id")[num].transform(lambda s: s.fillna(s.median()))
    df[num] = df[num].fillna(df[num].median()).fillna(0.0)
    return df, num
