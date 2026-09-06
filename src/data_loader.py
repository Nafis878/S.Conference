"""
SSAQS data loading, cleaning and daily aggregation.

Produces one row per participant-day, merging the daily self-report questionnaire
with daily aggregates of the six Fitbit sensor streams plus course metadata.

Key correctness details (all verified empirically against the real dataset):

1.  TIMEZONE.  activity_level / oxygen / sleep / steps timestamps carry a "Z"
    suffix and are genuine UTC.  hrv.csv timestamps are naive LOCAL time.  All
    participants report timeZoneOffset = -21600 s (UTC-6).  Verified by the
    diurnal profile: after shifting the Z-files by -6 h, step counts bottom out
    at 01:00-04:00 local and SpO2 sampling peaks at 00:00-05:00 local (Fitbit
    measures SpO2 during sleep), while raw hrv.csv already clusters 22:00-08:00.
    Failing to convert misassigns ~25% of each day's sensor data to the wrong day.

2.  SLEEP DATE.  sleep.csv timestamps are sleep ONSET (local hour peaks at 23:00).
    A night is attributed to the morning the participant wakes: local onset hour
    >= 18 -> next calendar day.

3.  SpO2.  Exactly-50.0 is a device failure sentinel (19.3% of readings) and
    values < 70 are artifacts.  The 70-100 window is kept.

4.  FITBIT STRESS.  Rows with CALCULATION_FAILED == true are dropped before
    aggregation (24.5% of stress rows across the cohort).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from utils import Config, RAW_DIR, PROCESSED_DIR, ensure_dirs, ABS_BINS, CLASS_NAMES

log = logging.getLogger("ssaqs.data")

SENSOR_FILES = ["activity_level", "hrv", "oxygen", "sleep", "steps", "stress"]
ACTIVITY_LEVELS = ["SEDENTARY", "LIGHTLY_ACTIVE", "MODERATELY_ACTIVE", "VERY_ACTIVE"]


# ---------------------------------------------------------------------------
# Low-level readers
# ---------------------------------------------------------------------------
def _read_csv(path):
    """Read a CSV, tolerating empty/corrupt files (returns None)."""
    try:
        if not Path(path).exists() or Path(path).stat().st_size == 0:
            return None
        df = pd.read_csv(path, encoding="utf-8-sig")
        return df if len(df) else None
    except Exception as exc:                       # corrupted CSV -> skip the stream
        log.warning("could not read %s (%s)", path, exc)
        return None


def _to_local(ts, offset_seconds, already_local=False):
    """Convert a timestamp Series to naive LOCAL time.

    Z-suffixed (UTC) streams are shifted by ``offset_seconds``; hrv.csv is
    already local and is only parsed.  Unparseable timestamps become NaT.
    """
    s = pd.to_datetime(ts, format="mixed", errors="coerce", utc=True)
    s = s.dt.tz_localize(None)
    if already_local:
        return s
    return s + pd.to_timedelta(offset_seconds, unit="s")


def _daily_stats(df, value_col, date_col, prefix, stats=("mean", "std", "min", "max")):
    """Aggregate a within-day sensor stream to daily statistics."""
    g = df.groupby(date_col)[value_col].agg(list(stats) + ["count"])
    g.columns = ["%s%s_%s" % (prefix, value_col, c) for c in list(stats) + ["count"]]
    return g


# ---------------------------------------------------------------------------
# Per-stream loaders (each returns a DataFrame indexed by local date)
# ---------------------------------------------------------------------------
def load_daily_questions(user_dir, cfg):
    """Load the daily self-report questionnaire, indexed by local date.

    timeStampStart (Unix, UTC) is the moment the participant began answering;
    it is converted to local time with the row's own timeZoneOffset.
    """
    df = _read_csv(Path(user_dir) / "daily_questions.csv")
    if df is None:
        return None, None
    off = df["timeZoneOffset"].astype(float).fillna(-21600.0)
    start = pd.to_numeric(df["timeStampStart"], errors="coerce")
    # Fall back to timeStampSent if the start stamp is corrupt.
    start = start.fillna(pd.to_numeric(df.get("timeStampSent"), errors="coerce"))
    local = pd.to_datetime(start + off, unit="s", errors="coerce")
    out = pd.DataFrame({
        "date": local.dt.normalize(),
        "answer_hour": local.dt.hour + local.dt.minute / 60.0,
        "self_stress": pd.to_numeric(df["stress"], errors="coerce"),
        "self_anxiety": pd.to_numeric(df["anxiety"], errors="coerce"),
        "response_latency_s": pd.to_numeric(df["timeStampStop"], errors="coerce")
                              - pd.to_numeric(df["timeStampStart"], errors="coerce"),
    }).dropna(subset=["date", "self_stress"])
    # One questionnaire per day is the norm; if a day has two, keep the first.
    out = out.sort_values("date").drop_duplicates("date", keep="first").set_index("date")
    return out, float(off.iloc[0])


def load_hrv(user_dir, offset):
    """Nightly HRV -> daily mean/std/min/max of rmssd, LF, HF, and LF/HF ratio."""
    df = _read_csv(Path(user_dir) / "hrv.csv")
    if df is None:
        return None
    # hrv.csv is naive LOCAL time (verified: clusters 22:00-08:00).
    ts = _to_local(df["timestamp"], offset, already_local=True)
    df = df.assign(_d=ts.dt.normalize()).dropna(subset=["_d"])
    for c in ("rmssd", "coverage", "low_frequency", "high_frequency"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["rmssd"].between(1, 400)]                       # physiological plausibility
    df["lf_hf"] = df["low_frequency"] / df["high_frequency"].replace(0, np.nan)
    parts = [
        _daily_stats(df, "rmssd", "_d", "hrv_"),
        _daily_stats(df, "low_frequency", "_d", "hrv_", stats=("mean", "std")),
        _daily_stats(df, "high_frequency", "_d", "hrv_", stats=("mean", "std")),
        _daily_stats(df, "lf_hf", "_d", "hrv_", stats=("mean", "std")),
        _daily_stats(df, "coverage", "_d", "hrv_", stats=("mean",)),
    ]
    out = pd.concat(parts, axis=1)
    return out.drop(columns=[c for c in out.columns if c.endswith("_count")][1:], errors="ignore")


def load_sleep(user_dir, offset, cfg):
    """Nightly sleep score / deep-sleep minutes attributed to the WAKE date."""
    df = _read_csv(Path(user_dir) / "sleep.csv")
    if df is None:
        return None
    ts = _to_local(df["timestamp"], offset)                    # Z-suffixed -> true UTC
    df = df.assign(_t=ts).dropna(subset=["_t"])
    # Sleep onset (peaks at 23:00 local) belongs to the following morning.
    roll = (df["_t"].dt.hour >= cfg.sleep_evening_cutoff_hour).astype(int)
    df["_d"] = (df["_t"].dt.normalize() + pd.to_timedelta(roll, unit="D"))
    df["overall_score"] = pd.to_numeric(df["overall_score"], errors="coerce")
    df["deep_sleep_in_minutes"] = pd.to_numeric(df["deep_sleep_in_minutes"], errors="coerce")
    df["_onset_h"] = df["_t"].dt.hour + df["_t"].dt.minute / 60.0
    # Wrap onset onto a continuous night axis (23:00 -> -1.0) so std is meaningful.
    df["_onset_c"] = np.where(df["_onset_h"] > 12, df["_onset_h"] - 24.0, df["_onset_h"])
    out = df.groupby("_d").agg(
        slp_overall_score=("overall_score", "mean"),
        slp_deep_minutes=("deep_sleep_in_minutes", "mean"),
        slp_onset_hour=("_onset_c", "mean"),
        slp_n_records=("overall_score", "size"),
    )
    return out


def load_steps(user_dir, offset):
    """Intraday step counts -> daily total, peak and active-minute count."""
    df = _read_csv(Path(user_dir) / "steps.csv")
    if df is None:
        return None
    ts = _to_local(df["timestamp"], offset)
    df = df.assign(_d=ts.dt.normalize()).dropna(subset=["_d"])
    df["steps"] = pd.to_numeric(df["steps"], errors="coerce")
    return df.groupby("_d").agg(
        stp_total=("steps", "sum"),
        stp_max=("steps", "max"),
        stp_mean=("steps", "mean"),
        stp_active_minutes=("steps", "size"),
    )


def load_activity(user_dir, offset):
    """Minute-level activity levels -> daily minutes and share per intensity band."""
    df = _read_csv(Path(user_dir) / "activity_level.csv")
    if df is None:
        return None
    ts = _to_local(df["timestamp"], offset)
    df = df.assign(_d=ts.dt.normalize()).dropna(subset=["_d"])
    tab = df.pivot_table(index="_d", columns="level", values="timestamp",
                         aggfunc="size").reindex(columns=ACTIVITY_LEVELS).fillna(0.0)
    tab.columns = ["act_%s_min" % c.lower() for c in tab.columns]
    total = tab.sum(axis=1).replace(0, np.nan)
    for c in list(tab.columns):
        tab[c.replace("_min", "_pct")] = 100.0 * tab[c] / total
    tab["act_wear_minutes"] = total
    # Single scalar intensity summary: minutes weighted by band (0..3).
    weights = np.arange(len(ACTIVITY_LEVELS))
    tab["act_intensity_index"] = (
        tab[["act_%s_min" % c.lower() for c in ACTIVITY_LEVELS]].values * weights
    ).sum(axis=1) / total
    return tab


def load_oxygen(user_dir, offset, cfg):
    """Nocturnal SpO2 -> daily mean/min/std after removing the failure sentinel."""
    df = _read_csv(Path(user_dir) / "oxygen.csv")
    if df is None:
        return None
    ts = _to_local(df["timestamp"], offset)
    df = df.assign(_d=ts.dt.normalize()).dropna(subset=["_d"])
    v = pd.to_numeric(df["value"], errors="coerce")
    # 50.0 exactly is Fitbit's failure sentinel; < 70 is not physiological.
    v = v.mask(v == cfg.spo2_sentinel)
    df["value"] = v.where(v.between(cfg.spo2_min, cfg.spo2_max))
    df = df.dropna(subset=["value"])
    if df.empty:
        return None
    out = df.groupby("_d")["value"].agg(["mean", "min", "std", "size"])
    out.columns = ["oxy_spo2_mean", "oxy_spo2_min", "oxy_spo2_std", "oxy_n_readings"]
    # Share of the night spent below 90% saturation - a desaturation burden proxy.
    out["oxy_pct_below_90"] = df.assign(b=(df["value"] < 90)).groupby("_d")["b"].mean() * 100.0
    return out


def load_fitbit_stress(user_dir, cfg):
    """Fitbit's own daily stress score, excluding CALCULATION_FAILED rows."""
    df = _read_csv(Path(user_dir) / "stress.csv")
    if df is None:
        return None
    n0 = len(df)
    if cfg.drop_failed_stress and "CALCULATION_FAILED" in df.columns:
        failed = df["CALCULATION_FAILED"].astype(str).str.strip().str.lower().isin(["true", "1"])
        df = df[~failed]
    if df.empty:
        return None
    d = pd.to_datetime(df["DATE"], errors="coerce").dt.normalize()   # already local, no Z
    out = pd.DataFrame({
        "fbs_stress_score": pd.to_numeric(df["STRESS_SCORE"], errors="coerce").values
    }, index=d).dropna()
    out = out.groupby(level=0).mean()
    out["fbs_failed_rate"] = 1.0 - (len(df) / max(n0, 1))
    return out


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def load_participant(user_dir, cfg):
    """Load and daily-align every stream for one participant."""
    uid = Path(user_dir).name
    dq, offset = load_daily_questions(user_dir, cfg)
    if dq is None or dq.empty:
        log.warning("participant %s: no usable daily_questions.csv - skipped", uid)
        return None
    if offset is None or not np.isfinite(offset):
        offset = -21600.0

    frames = {
        "hrv": load_hrv(user_dir, offset),
        "sleep": load_sleep(user_dir, offset, cfg),
        "steps": load_steps(user_dir, offset),
        "activity": load_activity(user_dir, offset),
        "oxygen": load_oxygen(user_dir, offset, cfg),
        "fitbit_stress": load_fitbit_stress(user_dir, cfg),
    }
    present = {k: v for k, v in frames.items() if v is not None and not v.empty}

    df = dq.copy()
    for name, f in present.items():
        f = f[~f.index.duplicated(keep="first")]
        df = df.join(f, how="left")

    df.insert(0, "user_id", int(uid))
    df["has_fitbit"] = len(present) > 0
    df["n_sensor_families"] = 0
    for name, f in present.items():
        # A family counts as present on a day if any of its columns is non-null.
        cols = [c for c in f.columns if c in df.columns]
        if cols:
            df["n_sensor_families"] += df[cols].notna().any(axis=1).astype(int)
    df = df.reset_index().rename(columns={"index": "date"})
    log.info("participant %-3s | %3d questionnaire days | sensors: %s",
             uid, len(df), ",".join(sorted(present)) or "NONE")
    return df


def build_dataset(cfg, raw_dir=None):
    """Walk data/raw, load every participant, merge course metadata, save CSV.

    Returns one row per participant-day with the raw self-report target
    (``self_stress``) plus all daily sensor aggregates.
    """
    raw_dir = Path(raw_dir or RAW_DIR)
    if not raw_dir.exists():
        raise FileNotFoundError("Raw data directory not found: %s" % raw_dir)

    user_dirs = sorted([p for p in raw_dir.iterdir() if p.is_dir() and p.name.isdigit()],
                       key=lambda p: int(p.name))
    if not user_dirs:
        raise FileNotFoundError(
            "No participant directories under %s. Run `python download_data.py` first." % raw_dir)
    log.info("found %d participant directories in %s", len(user_dirs), raw_dir)

    frames = [load_participant(p, cfg) for p in user_dirs]
    df = pd.concat([f for f in frames if f is not None], ignore_index=True)

    # --- course / university metadata --------------------------------------
    uc = _read_csv(raw_dir / "users-courses.csv")
    if uc is not None:
        uc = uc.rename(columns={"userid": "user_id"})
        df = df.merge(uc, on="user_id", how="left")
    cd = _read_csv(raw_dir / "course-details.csv")
    if cd is not None:
        cd = cd.rename(columns={"idcourse": "course"})
        cd["startDate"] = pd.to_datetime(cd["startDate"], format="%m/%d/%Y", errors="coerce")
        cd["endDate"] = pd.to_datetime(cd["endDate"], format="%m/%d/%Y", errors="coerce")
        keep = ["course", "startDate", "endDate", "semester",
                "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        df = df.merge(cd[[c for c in keep if c in cd.columns]], on="course", how="left")

    # --- drop under-sampled participants -----------------------------------
    counts = df.groupby("user_id").size()
    too_few = counts[counts < cfg.min_days_per_user].index.tolist()
    if too_few:
        log.warning("dropping %d participant(s) with < %d days: %s",
                    len(too_few), cfg.min_days_per_user, too_few)
        df = df[~df["user_id"].isin(too_few)]

    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)

    ensure_dirs()
    out_path = PROCESSED_DIR / "merged_dataset.csv"
    df.to_csv(out_path, index=False)
    log.info("merged dataset: %d participant-days x %d columns -> %s",
             len(df), df.shape[1], out_path)
    log.info("participants: %d total, %d with Fitbit data",
             df["user_id"].nunique(), df.loc[df["has_fitbit"], "user_id"].nunique())
    return df


# ---------------------------------------------------------------------------
# Target construction
# ---------------------------------------------------------------------------
def make_targets(df, cfg):
    """Attach the prediction target(s) to the merged dataset.

    NEXT-DAY FRAMING (cfg.horizon = 1): features observed on day t predict the
    self-reported stress of day t+1.  This is essential - with a same-day target
    the self-report feature group contains the label itself and Experiment 1
    becomes an identity mapping.

    Adds:
      target_reg          raw stress at t+horizon (0-100)
      target_cls_absolute Low/Medium/High by fixed 0-33/34-66/67-100 cut points
      target_cls_personalized within-participant tertiles of stress
      target              the active target selected by cfg.task/cfg.target_scheme
    """
    df = df.sort_values(["user_id", "date"]).copy()
    g = df.groupby("user_id")

    df["next_stress"] = g["self_stress"].shift(-cfg.horizon)
    df["next_date"] = g["date"].shift(-cfg.horizon)
    gap = (pd.to_datetime(df["next_date"]) - pd.to_datetime(df["date"])).dt.days

    if cfg.strict_consecutive:
        valid = gap.eq(cfg.horizon)
    else:
        valid = gap.notna()
    n_before = len(df)
    df["is_valid_pair"] = valid.fillna(False)

    df["target_reg"] = df["next_stress"]
    df["target_cls_absolute"] = pd.cut(
        df["next_stress"], bins=list(ABS_BINS), labels=list(CLASS_NAMES))

    # Personalized: within-participant tertiles. Ranking first breaks the heavy
    # ties (many repeated integer scores) that would otherwise make qcut fail.
    def _tertile(s):
        v = s.dropna()
        if v.nunique() < 3 or len(v) < 6:
            return pd.Series(index=s.index, dtype=object)
        try:
            q = pd.qcut(v.rank(method="first"), 3, labels=list(CLASS_NAMES))
        except ValueError:
            return pd.Series(index=s.index, dtype=object)
        return q.reindex(s.index)

    df["target_cls_personalized"] = (
        df.groupby("user_id")["next_stress"].apply(_tertile).reset_index(level=0, drop=True)
    )

    df = df[df["is_valid_pair"] & df["next_stress"].notna()].copy()
    log.info("next-day pairs: %d retained from %d participant-days (horizon=%d, strict=%s)",
             len(df), n_before, cfg.horizon, cfg.strict_consecutive)

    if cfg.task == "regression":
        df["target"] = df["target_reg"]
    else:
        col = "target_cls_%s" % cfg.target_scheme
        df["target"] = df[col]
        df = df[df["target"].notna()].copy()
        dist = df["target"].value_counts()
        ratio = dist.max() / max(dist.min(), 1)
        log.info("target=%s | class distribution: %s | imbalance %.2f:1",
                 col, dist.to_dict(), ratio)
    return df.reset_index(drop=True)
