"""
Fetch the SSAQS dataset from Zenodo into data/raw/.

    python download_data.py

If the network is unavailable the script prints manual instructions and, with
--synthetic, writes a schema-identical synthetic dataset so the pipeline can be
exercised end to end without the real data.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from utils import RAW_DIR, DATA_DIR, ensure_dirs, setup_logging  # noqa: E402

log = logging.getLogger("ssaqs.download")

RECORD_ID = "18706837"
API_URL = "https://zenodo.org/api/records/%s" % RECORD_ID
RECORD_URL = "https://zenodo.org/records/%s" % RECORD_ID
DOI = "10.5281/zenodo.18706837"
UA = {"User-Agent": "Mozilla/5.0 (compatible; SSAQS-research-pipeline/1.0)"}

MANUAL = """
--------------------------------------------------------------------------
  Could not download the SSAQS dataset automatically.

  Download it by hand from:
      %s
      (DOI %s, file "SSAQS dataset.zip", ~12 MB, CC-BY-4.0)

  Then extract it so that the participant folders sit directly under:
      %s
  i.e.  data/raw/1/daily_questions.csv, data/raw/2/..., plus
        data/raw/users-courses.csv and data/raw/course-details.csv

  Re-run this script with --synthetic to generate placeholder data instead.
--------------------------------------------------------------------------
""" % (RECORD_URL, DOI, RAW_DIR)


def already_present():
    """True if the raw directory already holds participant folders."""
    if not RAW_DIR.exists():
        return False
    dirs = [p for p in RAW_DIR.iterdir() if p.is_dir() and p.name.isdigit()]
    return len(dirs) >= 5


def list_files():
    """Query the Zenodo API for the record's downloadable files."""
    req = urllib.request.Request(API_URL, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        rec = json.load(r)
    return [(f["key"], f["links"]["self"], f.get("size", 0)) for f in rec["files"]]


def download(url, timeout=300):
    """Download a URL into memory, following Zenodo's redirect to storage."""
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_real():
    """Download and extract the real dataset. Returns True on success."""
    ensure_dirs()
    try:
        files = list_files()
        log.info("Zenodo record %s exposes %d file(s)", RECORD_ID, len(files))
        for k, _, s in files:
            log.info("  %s (%.1f MB)", k, s / 1e6)
        target = next((f for f in files if f[0].lower().endswith(".zip")), None)
        if target is None:
            log.error("no .zip asset found on the record")
            return False
        key, api_link, size = target
        log.info("downloading %s ...", key)
        try:
            blob = download(api_link)
        except Exception:
            # The API "self" link can 403; the public content URL works.
            alt = "%s/files/%s?download=1" % (RECORD_URL, urllib.parse.quote(key))
            log.info("api link failed, retrying via %s", alt)
            blob = download(alt)
        log.info("downloaded %.1f MB, extracting to %s", len(blob) / 1e6, RAW_DIR)
        zf = zipfile.ZipFile(io.BytesIO(blob))
        zf.extractall(RAW_DIR)
        (DATA_DIR / "SSAQS_dataset.zip").write_bytes(blob)
        n = len([p for p in RAW_DIR.iterdir() if p.is_dir() and p.name.isdigit()])
        log.info("extracted %d participant directories", n)
        return n > 0
    except Exception as exc:
        log.error("download failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Synthetic fallback - matches the real schema exactly
# ---------------------------------------------------------------------------
def make_synthetic(n_users=35, n_days=110, seed=42):
    """Write a schema-identical synthetic dataset (used only if Zenodo is blocked).

    Column names, dtypes, timezone conventions and the Fitbit quirks (the SpO2
    50.0 sentinel, CALCULATION_FAILED, UTC-vs-local mixing) are reproduced so the
    pipeline exercises the same code paths as on the real data.
    """
    rng = np.random.default_rng(seed)
    ensure_dirs()
    tz = -21600
    start = pd.Timestamp("2025-02-14")
    log.warning("WRITING SYNTHETIC PLACEHOLDER DATA - results are NOT real findings")

    rows_uc = []
    for u in range(1, n_users + 1):
        d = RAW_DIR / str(u)
        d.mkdir(parents=True, exist_ok=True)
        uni, course = (1, "A1") if u <= 10 else ((1, "A2") if u <= 20 else (2, "B"))
        rows_uc.append({"userid": u, "university": uni, "course": course})

        base = rng.uniform(15, 70)                       # participant stress baseline
        days = np.sort(rng.choice(np.arange(n_days), size=int(n_days * 0.85),
                                  replace=False))
        dates = [start + pd.Timedelta(days=int(x)) for x in days]
        stress = np.clip(base + rng.normal(0, 15, len(days)), 0, 100).round()
        anx = np.clip(stress + rng.normal(0, 12, len(days)), 0, 100).round()
        ts = [(int(d0.timestamp()) - tz + 3600 * 20) for d0 in dates]
        pd.DataFrame({
            "timeStampScheduled": ts, "timeStampSent": ts,
            "timeStampStart": ts, "timeStampStop": [t + 30 for t in ts],
            "originalTimeStampSent": 0, "timeZoneOffset": tz, "deltaUTC": 0,
            "stress": stress.astype(int), "anxiety": anx.astype(int),
        }).to_csv(d / "daily_questions.csv", index=False)

        if u in (3, 12, 14):                             # 3 participants lack Fitbit
            continue

        # HRV: naive LOCAL timestamps, nightly 5-minute samples
        hv = []
        for d0 in dates[::2]:
            for m in range(0, 300, 5):
                t = d0 + pd.Timedelta(hours=1, minutes=m)
                hv.append({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%S"),
                           "rmssd": round(rng.uniform(20, 90), 3),
                           "coverage": round(rng.uniform(0.8, 1.05), 3),
                           "low_frequency": round(rng.uniform(300, 3000), 3),
                           "high_frequency": round(rng.uniform(300, 2000), 3)})
        pd.DataFrame(hv).to_csv(d / "hrv.csv", index=False)

        # Sleep: UTC "Z" timestamps at sleep ONSET
        sl = [{"timestamp": (d0 + pd.Timedelta(hours=5, minutes=int(rng.integers(0, 180))))
               .strftime("%Y-%m-%dT%H:%M:%SZ"),
               "overall_score": int(rng.integers(55, 96)),
               "deep_sleep_in_minutes": int(rng.integers(30, 120))} for d0 in dates[::2]]
        pd.DataFrame(sl).to_csv(d / "sleep.csv", index=False)

        # Steps + activity: UTC "Z", intraday
        st, ac = [], []
        for d0 in dates:
            for h in range(12, 30):
                t = d0 + pd.Timedelta(hours=h)
                st.append({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                           "steps": int(rng.integers(0, 400))})
                ac.append({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                           "level": rng.choice(["SEDENTARY", "LIGHTLY_ACTIVE",
                                                "MODERATELY_ACTIVE", "VERY_ACTIVE"],
                                               p=[0.6, 0.25, 0.1, 0.05])})
        pd.DataFrame(st).to_csv(d / "steps.csv", index=False)
        pd.DataFrame(ac).to_csv(d / "activity_level.csv", index=False)

        # SpO2: UTC "Z", nocturnal, with the literal 50.0 failure sentinel
        ox = []
        for d0 in dates:
            for m in range(0, 240, 3):
                t = d0 + pd.Timedelta(hours=6, minutes=m)
                v = 50.0 if rng.random() < 0.19 else round(rng.uniform(85, 100), 1)
                ox.append({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "value": v})
        pd.DataFrame(ox).to_csv(d / "oxygen.csv", index=False)

        # Fitbit stress score with CALCULATION_FAILED
        sd = [{"DATE": d0.strftime("%Y-%m-%dT00:00:00"),
               "UPDATED_AT": (d0 + pd.Timedelta(hours=14)).strftime("%Y-%m-%dT%H:%M:%S.000"),
               "STRESS_SCORE": int(rng.integers(20, 95)),
               "CALCULATION_FAILED": "true" if rng.random() < 0.25 else "false"}
              for d0 in dates]
        pd.DataFrame(sd).to_csv(d / "stress.csv", index=False)

    pd.DataFrame(rows_uc).to_csv(RAW_DIR / "users-courses.csv", index=False)
    pd.DataFrame([
        {"idcourse": "A1", "undergraduate": 1, "startDate": "2/10/2025",
         "endDate": "6/15/2025", "semester": 4, "Monday": 1, "Tuesday": 0,
         "Wednesday": 0, "Thursday": 1, "Friday": 0, "startTime": "7:00", "endTime": "9:00"},
        {"idcourse": "A2", "undergraduate": 1, "startDate": "2/10/2025",
         "endDate": "6/15/2025", "semester": 4, "Monday": 1, "Tuesday": 0,
         "Wednesday": 0, "Thursday": 1, "Friday": 0, "startTime": "17:00", "endTime": "19:00"},
        {"idcourse": "B", "undergraduate": 1, "startDate": "2/10/2025",
         "endDate": "7/11/2025", "semester": 6, "Monday": 1, "Tuesday": 1,
         "Wednesday": 0, "Thursday": 1, "Friday": 0, "startTime": "9:30", "endTime": "11:00"},
    ]).to_csv(RAW_DIR / "course-details.csv", index=False)
    log.info("synthetic dataset written to %s", RAW_DIR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true",
                    help="Skip the download and write synthetic placeholder data")
    ap.add_argument("--force", action="store_true",
                    help="Re-download even if data/raw already looks populated")
    args = ap.parse_args()
    setup_logging(logfile="download.log")

    if args.synthetic:
        make_synthetic()
        return
    if already_present() and not args.force:
        log.info("data/raw already contains participant folders - nothing to do "
                 "(use --force to re-download)")
        return
    if fetch_real():
        log.info("SSAQS dataset ready. Next: python main.py --task classification "
                 "--experiment all")
    else:
        print(MANUAL)
        log.warning("falling back to synthetic data so the pipeline stays runnable")
        make_synthetic()


if __name__ == "__main__":
    import urllib.parse  # noqa: E402  (used in the retry path)
    main()
