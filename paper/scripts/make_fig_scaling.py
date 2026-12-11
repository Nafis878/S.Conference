"""Build Figure 3 (latex/figures/fig_scaling.pdf) from run_leakage_scaling.py's output.

Usage: python paper/scripts/make_fig_scaling.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = pd.read_csv(ROOT / "outputs" / "tables" / "table60_leakage_scaling_runs.csv")
OUT = ROOT / "paper" / "latex" / "figures" / "fig_scaling.pdf"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "pdf.fonttype": 42,
    "savefig.bbox": "tight",
})
C_K, C_L = "#D9822B", "#2F5C8A"  # same colours as Fig. 1 and Fig. 2

panels = [
    ("cohort_size", "n_participants", "Participants in cohort", "Gap narrows with cohort size", True),
    ("fingerprint_sd", "fingerprint_sd", "Fingerprint strength (person SD)", "Gap grows with identifiability", False),
    ("latent_icc", "outcome_icc", "Outcome ICC (realised)", "Gap grows with between-person share", False),
]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05), sharey=True, gridspec_kw=dict(wspace=0.24))
for ax, (sweep, xcol, xlabel, title, logx), letter in zip(axes, panels, "abc"):
    d = RUNS[RUNS.sweep == sweep]
    key = "value"
    m = d.groupby(key).agg(x=(xcol, "mean"), k=("auc_kfold", "mean"), s=("auc_subject", "mean")).reset_index()
    xs = d.groupby(key)[xcol].transform("mean")
    ax.scatter(xs, d.auc_kfold, s=6, color=C_K, alpha=0.35, lw=0)
    ax.scatter(xs, d.auc_subject, s=6, color=C_L, alpha=0.35, lw=0)
    ax.fill_between(m.x, m.s, m.k, color=C_K, alpha=0.14, lw=0)
    ax.plot(m.x, m.k, "-o", color=C_K, ms=3, lw=1.4)
    ax.plot(m.x, m.s, "-s", color=C_L, ms=3, lw=1.4)
    ax.axhline(0.5, color="#888888", lw=0.7, ls=":", zorder=0)
    if logx:
        ax.set_xscale("log")
        ax.set_xticks([15, 30, 60, 120, 240]); ax.set_xticklabels(["15", "30", "60", "120", "240"])
        ax.minorticks_off()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.margins(x=0.05)
    ax.text(-0.17 if letter == "a" else -0.12, 1.04, letter, transform=ax.transAxes,
            fontweight="bold", fontsize=9)
axes[0].set_ylabel("AUC (true AUC = 0.500)")
axes[0].text(0.97, 0.93, "random 10-fold", color=C_K, fontsize=7, ha="right", transform=axes[0].transAxes)
axes[0].text(0.97, 0.06, "subject-wise", color=C_L, fontsize=7, ha="right", transform=axes[0].transAxes)
fig.savefig(OUT, dpi=400)
print("wrote", OUT)
