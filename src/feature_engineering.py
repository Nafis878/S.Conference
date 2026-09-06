"""
Feature construction across the three modality groups.

Group A (prefix ``sr_`` / ``cal_``)  self-report + academic-calendar context
Group B (prefix ``hrv_ slp_ act_ stp_ oxy_ fbs_``)  wearable / physiological
Group C  = A + B + cross-modal interactions (prefix ``x_``)

CAUSALITY
---------
The target is stress on day t+1, so every feature may use data up to and
including day t.  Rolling windows are therefore right-closed at t and all
within-participant normalisation uses *expanding* statistics (past only), never
whole-series statistics, which would leak future information backwards.

COHORT
------
All three experiments are fitted and scored on the IDENTICAL set of rows so the
comparison is a fair head-to-head.  The cohort is the set of next-day pairs from
participants who have Fitbit data, on days where at least one sensor family
reported.  Sensor gaps are then imputed within participant (forward-fill up to
``cfg.ffill_limit`` days, then participant median, then cohort median) and each
sensor family carries a binary missingness indicator.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from utils import (Config, MODEL_DIR, PROCESSED_DIR, ensure_dirs, modality_of,
                   WEARABLE_PREFIXES)

log = logging.getLogger("ssaqs.features")

SENSOR_FAMILIES = {
    "hrv_": "hrv_rmssd_mean",
    "slp_": "slp_overall_score",
    "act_": "act_wear_minutes",
    "stp_": "stp_total",
    "oxy_": "oxy_spo2_mean",
    "fbs_": "fbs_stress_score",
}


def _roll(g, col, window, stat="mean"):
    """Right-closed rolling statistic over a participant's own history (past incl. t).

    ``transform`` is used rather than ``rolling`` on the groupby directly so the
    result keeps the original frame index instead of a (user_id, row) MultiIndex.
    """
    return g[col].transform(
        lambda s: getattr(s.rolling(window, min_periods=2), stat)())


# ---------------------------------------------------------------------------
# Group A: self-report + calendar
# ---------------------------------------------------------------------------
def add_self_report_features(df):
    """Build Group A features from the daily questionnaire and academic calendar."""
    df = df.sort_values(["user_id", "date"]).copy()
    g = df.groupby("user_id")

    df["sr_stress"] = df["self_stress"]
    df["sr_anxiety"] = df["self_anxiety"]
    df["sr_stress_anxiety_product"] = df["self_stress"] * df["self_anxiety"] / 100.0
    df["sr_stress_anxiety_ratio"] = df["self_stress"] / (df["self_anxiety"] + 1.0)
    df["sr_stress_anxiety_diff"] = df["self_stress"] - df["self_anxiety"]

    for col, name in (("self_stress", "stress"), ("self_anxiety", "anxiety")):
        for w in (3, 7):
            df["sr_%s_roll%d_mean" % (name, w)] = _roll(g, col, w, "mean")
            df["sr_%s_roll%d_std" % (name, w)] = _roll(g, col, w, "std")
        df["sr_delta_%s" % name] = g[col].diff()
        # Deviation from the participant's own history so far (expanding = causal).
        exp_mean = g[col].transform(lambda s: s.expanding(min_periods=3).mean())
        exp_std = g[col].transform(lambda s: s.expanding(min_periods=3).std())
        df["sr_%s_dev_from_own_mean" % name] = df[col] - exp_mean
        df["sr_%s_z_own" % name] = (df[col] - exp_mean) / exp_std.replace(0, np.nan)

    df["sr_stress_volatility7"] = _roll(g, "self_stress", 7, "std")
    df["sr_answer_hour"] = df["answer_hour"]
    df["sr_response_latency_s"] = df["response_latency_s"].clip(0, 3600)
    df["sr_days_since_last_report"] = g["date"].diff().dt.days

    # --- academic calendar context (known a priori, needs no sensor) --------
    dt = pd.to_datetime(df["date"])
    df["cal_dow"] = dt.dt.dayofweek
    df["cal_is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    # The target is day t+1, so "is tomorrow a class day" is legitimately known.
    daymap = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    tomorrow_dow = (dt + pd.Timedelta(days=1)).dt.dayofweek
    cls = np.zeros(len(df))
    for i, d in enumerate(daymap):
        if d in df.columns:
            cls = np.where(tomorrow_dow.values == i,
                           pd.to_numeric(df[d], errors="coerce").fillna(0).values, cls)
    df["cal_tomorrow_is_class_day"] = cls
    start = pd.to_datetime(df.get("startDate"), errors="coerce")
    end = pd.to_datetime(df.get("endDate"), errors="coerce")
    df["cal_days_into_term"] = (dt - start).dt.days
    df["cal_days_to_term_end"] = (end - dt).dt.days
    span = (end - start).dt.days.replace(0, np.nan)
    df["cal_term_progress"] = df["cal_days_into_term"] / span
    df["cal_semester"] = pd.to_numeric(df.get("semester"), errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Group B: wearable dynamics
# ---------------------------------------------------------------------------
def add_wearable_features(df):
    """Add temporal dynamics on top of the daily sensor aggregates."""
    df = df.sort_values(["user_id", "date"]).copy()
    g = df.groupby("user_id")

    dynamic = {
        "hrv_rmssd_mean": "hrv_rmssd",
        "hrv_lf_hf_mean": "hrv_lfhf",
        "slp_overall_score": "slp_score",
        "slp_deep_minutes": "slp_deep",
        "stp_total": "stp_total",
        "act_intensity_index": "act_intensity",
        "oxy_spo2_mean": "oxy_spo2",
        "fbs_stress_score": "fbs_score",
    }
    for col, short in dynamic.items():
        if col not in df.columns:
            continue
        pre = short.split("_")[0] + "_"
        df["%s%s_roll3" % (pre, short)] = _roll(g, col, 3, "mean")
        df["%s%s_roll7" % (pre, short)] = _roll(g, col, 7, "mean")
        df["%s%s_delta" % (pre, short)] = g[col].diff()
        exp_mean = g[col].transform(lambda s: s.expanding(min_periods=3).mean())
        exp_std = g[col].transform(lambda s: s.expanding(min_periods=3).std())
        df["%s%s_z_own" % (pre, short)] = (df[col] - exp_mean) / exp_std.replace(0, np.nan)

    # Sleep regularity: variability of sleep-onset clock time over the last week.
    if "slp_onset_hour" in df.columns:
        df["slp_regularity_7d"] = _roll(g, "slp_onset_hour", 7, "std")
    # Activity fragmentation: how much daily step volume swings week to week.
    if "stp_total" in df.columns:
        df["stp_variability_7d"] = _roll(g, "stp_total", 7, "std")
    return df


# ---------------------------------------------------------------------------
# Group C: cross-modal interactions
# ---------------------------------------------------------------------------
def add_cross_modal_features(df):
    """Interactions that only exist when both modalities are available."""
    df = df.sort_values(["user_id", "date"]).copy()
    g = df.groupby("user_id")

    if "fbs_stress_score" in df.columns:
        # Awareness gap: divergence between felt stress and the device's estimate.
        # Fitbit's score is inverted relative to self-report (high score = calm),
        # so it is flipped onto a common "higher = more stressed" axis first.
        fb_stress = 100.0 - df["fbs_stress_score"]
        df["x_fitbit_stress_aligned"] = fb_stress
        df["x_awareness_gap"] = (df["self_stress"] - fb_stress).abs()
        df["x_awareness_gap_signed"] = df["self_stress"] - fb_stress
        # Re-group: the columns above did not exist when `g` was created.
        g2 = df.groupby("user_id")
        df["x_gap_roll7"] = _roll(g2, "x_awareness_gap", 7, "mean")
        # Rolling per-participant agreement between the two stress channels.
        corr = pd.Series(np.nan, index=df.index, dtype=float)
        for _, idx in df.groupby("user_id").groups.items():
            sub = df.loc[idx]
            corr.loc[idx] = (sub["self_stress"].rolling(7, min_periods=4)
                             .corr(sub["x_fitbit_stress_aligned"]).values)
        df["x_self_fitbit_corr7"] = corr

    if "slp_overall_score" in df.columns:
        df["x_sleep_x_stress"] = (df["slp_overall_score"] * df["self_stress"]) / 100.0
        df["x_poor_sleep_high_stress"] = ((100.0 - df["slp_overall_score"]) *
                                          df["self_stress"]) / 100.0
    if "hrv_rmssd_mean" in df.columns:
        df["x_hrv_x_stress"] = (df["hrv_rmssd_mean"] * df["self_stress"]) / 100.0
        df["x_hrv_per_anxiety"] = df["hrv_rmssd_mean"] / (df["self_anxiety"] + 1.0)
    if "stp_total" in df.columns:
        df["x_steps_x_stress"] = (df["stp_total"] / 1000.0) * df["self_stress"] / 100.0
    return df


# ---------------------------------------------------------------------------
# Cohort, imputation, scaling
# ---------------------------------------------------------------------------
def build_cohort(df, cfg):
    """Restrict to the common analysis cohort shared by all three experiments."""
    n0 = len(df)
    df = df[df["has_fitbit"]].copy()
    n_fb = len(df)
    df = df[df["n_sensor_families"] >= 1].copy()
    counts = df.groupby("user_id").size()
    keep = counts[counts >= cfg.min_days_per_user].index
    dropped = sorted(set(counts.index) - set(keep))
    df = df[df["user_id"].isin(keep)].copy()
    log.info("cohort: %d pairs -> %d (Fitbit users) -> %d (>=1 sensor family, "
             ">=%d days/user)", n0, n_fb, len(df), cfg.min_days_per_user)
    if dropped:
        log.info("  participants excluded for too few modelling days: %s", dropped)
    log.info("  final cohort: %d participant-days, %d participants",
             len(df), df["user_id"].nunique())
    return df.reset_index(drop=True)


def impute_features(df, feature_cols, cfg):
    """Within-participant imputation plus per-family missingness indicators."""
    df = df.sort_values(["user_id", "date"]).copy()

    if cfg.add_missing_indicators:
        for pre, probe in SENSOR_FAMILIES.items():
            if probe in df.columns:
                name = "%smissing" % pre
                df[name] = df[probe].isna().astype(int)
                if name not in feature_cols:
                    feature_cols.append(name)

    num = [c for c in feature_cols if c in df.columns]
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    before = df[num].isna().mean().mean()

    # 1. short gaps: carry the participant's last observation forward
    df[num] = (df.groupby("user_id")[num]
                 .transform(lambda s: s.ffill(limit=cfg.ffill_limit)))
    # 2. remaining gaps: that participant's own median
    df[num] = df.groupby("user_id")[num].transform(lambda s: s.fillna(s.median()))
    # 3. participants with no observation at all for a feature: cohort median
    df[num] = df[num].fillna(df[num].median())
    # 4. degenerate all-NaN columns
    df[num] = df[num].fillna(0.0)

    after = df[num].isna().mean().mean()
    log.info("imputation: mean missing rate %.1f%% -> %.1f%%", 100 * before, 100 * after)
    return df, feature_cols


def assert_no_leakage(df, feature_cols, threshold=0.95):
    """Guard against target leakage into the feature matrix.

    The whole design rests on the target being day t+1 while every feature comes
    from day t or earlier.  If a same-day-target feature ever crept back in, one
    column would correlate near-perfectly with ``next_stress``.  The healthy
    ceiling here is the day-to-day autocorrelation of stress (~0.62), so anything
    above 0.95 means the shift was lost somewhere.
    """
    if "next_stress" not in df.columns:
        return
    corr = df[feature_cols].corrwith(df["next_stress"], method="spearman").abs()
    worst = corr.dropna().sort_values(ascending=False)
    if worst.empty:
        return
    if worst.iloc[0] > threshold:
        raise AssertionError(
            "Target leakage: '%s' correlates %.3f with next-day stress "
            "(threshold %.2f)" % (worst.index[0], worst.iloc[0], threshold))
    log.info("leakage check passed: highest |rho| with next-day stress is "
             "%.3f (%s)", worst.iloc[0], worst.index[0])


def build_features(df, cfg, save=True):
    """Full feature pipeline: A + B + cross-modal, cohort restriction, imputation.

    Returns ``(dataframe, feature_columns)``.  Features are returned UNSCALED:
    scaling happens inside each cross-validation fold (see models.py) so that no
    test-fold statistics leak into training.  A whole-cohort scaler is still
    fitted and persisted for reproducibility of the reported descriptives.
    """
    df = add_self_report_features(df)
    df = add_wearable_features(df)
    df = add_cross_modal_features(df)
    df = build_cohort(df, cfg)

    feature_cols = [c for c in df.columns if modality_of(c) != "Other"]
    # Drop constant / all-missing columns.
    drop = [c for c in feature_cols
            if df[c].isna().all() or df[c].nunique(dropna=True) <= 1]
    if drop:
        log.info("dropping %d constant/empty features: %s", len(drop), drop)
        feature_cols = [c for c in feature_cols if c not in drop]

    df, feature_cols = impute_features(df, feature_cols, cfg)

    counts = {}
    for c in feature_cols:
        counts[modality_of(c)] = counts.get(modality_of(c), 0) + 1
    log.info("features built: %d total | %s", len(feature_cols), counts)

    assert_no_leakage(df, feature_cols)

    if save:
        ensure_dirs()
        scaler = StandardScaler().fit(df[feature_cols])
        import joblib
        joblib.dump({"scaler": scaler, "feature_cols": feature_cols},
                    MODEL_DIR / "global_scaler.joblib")
        keep = (["user_id", "date", "self_stress", "self_anxiety", "next_stress",
                 "target", "target_reg", "target_cls_absolute",
                 "target_cls_personalized", "university", "course"] + feature_cols)
        out = df[[c for c in keep if c in df.columns]]
        out.to_csv(PROCESSED_DIR / "features.csv", index=False)
        log.info("features saved -> %s", PROCESSED_DIR / "features.csv")
    return df, feature_cols


def feature_description_table(feature_cols):
    """Table 2: every feature with its modality group and a short description."""
    desc_map = [
        ("sr_stress", "Self-reported stress on day t (0-100)"),
        ("sr_anxiety", "Self-reported anxiety on day t (0-100)"),
        ("sr_stress_anxiety_product", "Stress x anxiety interaction (scaled)"),
        ("sr_stress_anxiety_ratio", "Stress / (anxiety+1) ratio"),
        ("sr_stress_anxiety_diff", "Stress minus anxiety"),
        ("_roll3_mean", "3-day moving average (right-closed at t)"),
        ("_roll7_mean", "7-day moving average (right-closed at t)"),
        ("_roll3_std", "3-day moving standard deviation"),
        ("_roll7_std", "7-day moving standard deviation"),
        ("sr_delta_", "Day-over-day change (t minus t-1)"),
        ("_dev_from_own_mean", "Deviation from participant's expanding mean"),
        ("_z_own", "Within-participant expanding z-score (causal)"),
        ("sr_stress_volatility7", "7-day standard deviation of stress"),
        ("sr_answer_hour", "Local clock hour the questionnaire was answered"),
        ("sr_response_latency_s", "Seconds taken to complete the questionnaire"),
        ("sr_days_since_last_report", "Days since previous questionnaire"),
        ("cal_dow", "Day of week (0=Mon)"),
        ("cal_is_weekend", "Weekend indicator"),
        ("cal_tomorrow_is_class_day", "Target day falls on a scheduled class day"),
        ("cal_days_into_term", "Days elapsed since term start"),
        ("cal_days_to_term_end", "Days remaining until term end (exam proximity)"),
        ("cal_term_progress", "Fraction of the term elapsed"),
        ("cal_semester", "Semester number of the participant's course"),
        ("hrv_rmssd", "Nightly RMSSD heart-rate variability (ms)"),
        ("hrv_low_frequency", "HRV low-frequency power"),
        ("hrv_high_frequency", "HRV high-frequency power"),
        ("hrv_lf_hf", "LF/HF ratio (sympathovagal balance)"),
        ("hrv_lfhf", "LF/HF ratio (sympathovagal balance)"),
        ("slp_score", "Fitbit nightly sleep score (0-100)"),
        ("slp_deep", "Minutes of deep sleep"),
        ("act_intensity", "Mean activity-band intensity (0-3)"),
        ("oxy_spo2", "Nocturnal SpO2 (%)"),
        ("fbs_score", "Fitbit stress-management score"),
        ("hrv_coverage_mean", "HRV measurement coverage quality"),
        ("slp_overall_score", "Fitbit nightly sleep score (0-100)"),
        ("slp_deep_minutes", "Minutes of deep sleep"),
        ("slp_onset_hour", "Sleep onset clock time (night-centred)"),
        ("slp_regularity_7d", "7-day SD of sleep onset (sleep regularity)"),
        ("slp_n_records", "Number of sleep records that night"),
        ("stp_total", "Total daily step count"),
        ("stp_max", "Peak per-minute step count"),
        ("stp_mean", "Mean per-minute step count while worn"),
        ("stp_active_minutes", "Minutes with any step activity"),
        ("stp_variability_7d", "7-day SD of daily step total"),
        ("act_sedentary", "Sedentary activity minutes / share"),
        ("act_lightly_active", "Lightly active minutes / share"),
        ("act_moderately_active", "Moderately active minutes / share"),
        ("act_very_active", "Very active minutes / share"),
        ("act_wear_minutes", "Total minutes the device was worn"),
        ("act_intensity_index", "Mean activity-band intensity (0-3)"),
        ("oxy_spo2_mean", "Mean nocturnal SpO2 (%)"),
        ("oxy_spo2_min", "Minimum nocturnal SpO2 (%)"),
        ("oxy_spo2_std", "SpO2 variability across the night"),
        ("oxy_pct_below_90", "Share of night below 90% saturation"),
        ("oxy_n_readings", "Number of valid SpO2 readings"),
        ("fbs_stress_score", "Fitbit stress-management score (failed rows removed)"),
        ("fbs_failed_rate", "Share of the participant's failed stress calculations"),
        ("missing", "Binary indicator: sensor family absent that day"),
        ("x_fitbit_stress_aligned", "Fitbit score flipped to a higher=more-stressed axis"),
        ("x_awareness_gap", "|self-reported stress - device stress| (awareness gap)"),
        ("x_awareness_gap_signed", "Signed self-report minus device stress"),
        ("x_gap_roll7", "7-day mean awareness gap"),
        ("x_self_fitbit_corr7", "7-day rolling correlation of self-report and device"),
        ("x_sleep_x_stress", "Sleep score x self-reported stress"),
        ("x_poor_sleep_high_stress", "Sleep deficit x self-reported stress"),
        ("x_hrv_x_stress", "RMSSD x self-reported stress"),
        ("x_hrv_per_anxiety", "RMSSD per unit anxiety"),
        ("x_steps_x_stress", "Step volume x self-reported stress"),
    ]

    # Transform suffixes are stripped first and re-attached as a qualifier, so
    # e.g. sr_anxiety_roll3_std reads as the anxiety base plus "3-day SD" rather
    # than matching the bare base name and losing the transform.
    transforms = [
        ("_roll3_mean", "3-day moving average"),
        ("_roll7_mean", "7-day moving average"),
        ("_roll3_std", "3-day moving SD"),
        ("_roll7_std", "7-day moving SD"),
        ("_roll3", "3-day moving average"),
        ("_roll7", "7-day moving average"),
        ("_dev_from_own_mean", "deviation from the participant's expanding mean"),
        ("_z_own", "within-participant expanding z-score"),
        ("_delta", "day-over-day change"),
    ]

    def describe(col):
        base_col, qualifier = col, None
        for suf, text in transforms:
            if col.endswith(suf):
                base_col, qualifier = col[: -len(suf)], text
                break
        if col.startswith("sr_delta_"):
            base_col, qualifier = "sr_" + col[len("sr_delta_"):], "day-over-day change"

        best_key, best_text = "", None
        for key, text in desc_map:
            if key in base_col and len(key) > len(best_key):
                best_key, best_text = key, text
        if best_text is None:
            for key, text in desc_map:
                if key in col and len(key) > len(best_key):
                    best_key, best_text = key, text
        if best_text is None:
            return "Derived feature"
        return "%s - %s" % (best_text, qualifier) if qualifier else best_text

    rows = [{"feature": c, "modality": modality_of(c), "description": describe(c)}
            for c in feature_cols]
    return (pd.DataFrame(rows)
            .sort_values(["modality", "feature"])
            .reset_index(drop=True))
