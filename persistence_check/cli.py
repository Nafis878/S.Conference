"""Command-line entry point: persistence-check <csv> --value ... --group ... --time ..."""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .core import persistence_report, predictability_budget, variance_components


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="persistence-check",
        description="Naive-baseline and variance diagnostics for wearable affect data.")
    ap.add_argument("csv", help="CSV with one row per participant-observation")
    ap.add_argument("--value", required=True, help="outcome column (e.g. stress)")
    ap.add_argument("--group", required=True, help="participant id column")
    ap.add_argument("--time", required=True, help="date/time column")
    ap.add_argument("--bins", default=None,
                    help="comma-separated class cut points, e.g. '-0.001,33,66,100'")
    ap.add_argument("--horizon", type=int, default=1)
    a = ap.parse_args(argv)

    df = pd.read_csv(a.csv)
    df[a.time] = pd.to_datetime(df[a.time], errors="coerce")
    bins = [float(x) for x in a.bins.split(",")] if a.bins else None

    rep = persistence_report(df, a.value, a.group, a.time, bins=bins,
                             horizon=a.horizon)
    print("\n=== PERSISTENCE CHECK ===")
    for c in rep.columns:
        v = rep.iloc[0][c]
        print("  %-26s %s" % (c, round(v, 4) if isinstance(v, float) else v))

    vc = variance_components(df, a.value, a.group)
    bud = predictability_budget(vc)
    if len(bud):
        print("\n=== PREDICTABILITY BUDGET ===")
        print(bud.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
