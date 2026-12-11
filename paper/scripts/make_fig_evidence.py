"""Rebuild Figure 2 (latex/figures/fig_evidence.pdf) from the result tables.

Usage: python paper/scripts/make_fig_evidence.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "outputs" / "tables"
OUT = ROOT / "paper" / "latex" / "figures" / "fig_evidence.pdf"

inf = pd.read_csv(T / "table58_inflation_vs_effect_size.csv")
inf = inf[inf.true_effect_sd <= 2.0]
thr = pd.read_csv(T / "table33_threshold_sensitivity.csv")

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "pdf.fonttype": 42,
    "savefig.bbox": "tight",
})
C_K, C_L = "#D9822B", "#2F5C8A"
C_S, C_M, C_W = "#1B1B1B", "#8E5AA8", "#9A9A9A"

fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 3.9), gridspec_kw=dict(hspace=0.62))
x = inf.true_effect_sd.values
a.fill_between(x, inf.auc_loso, inf.auc_kfold, color=C_K, alpha=0.16, lw=0)
a.plot(x, inf.auc_kfold, "-o", color=C_K, ms=3, lw=1.4)
a.plot(x, inf.auc_loso, "-s", color=C_L, ms=3, lw=1.4)
a.axhline(0.5, color="#BBBBBB", lw=0.7, ls=":", zorder=0)
a.text(2.05, 0.63, "random 10-fold", color=C_K, fontsize=7, ha="right")
a.text(2.05, 0.555, "subject-wise (LOSO)", color=C_L, fontsize=7, ha="right")
a.annotate("+0.108", xy=(0, 0.526), xytext=(0.13, 0.43), fontsize=7, color=C_K,
           arrowprops=dict(arrowstyle="-", color=C_K, lw=0.6))
a.annotate("+0.014", xy=(1.0, 0.959), xytext=(1.15, 0.80), fontsize=7, color=C_K,
           arrowprops=dict(arrowstyle="-", color=C_K, lw=0.6))
a.set_xlabel("True feature–outcome effect (SD units)")
a.set_ylabel("AUC")
a.set_ylim(0.40, 1.04); a.set_xlim(-0.09, 2.09)
a.set_title("Leakage is largest where the true signal is weakest")
a.text(-0.17, 1.02, "a", transform=a.transAxes, fontweight="bold", fontsize=9)

c = thr.cut.values
for col, colr, lab, mk, dy in [("auc_self_report", C_S, "self-report", "o", 0.0),
                               ("auc_multimodal", C_M, "multimodal", "^", -0.012),
                               ("auc_wearable", C_W, "wearable only", "s", 0.0)]:
    b.plot(c, thr[col], "-" + mk, color=colr, ms=3, lw=1.3)
    b.text(c[-1] + 1.2, thr[col].values[-1] + dy, lab, color=colr, fontsize=7, va="center")
b.axhline(0.5, color="#BBBBBB", lw=0.7, ls=":", zorder=0)
b.set_xlim(53.5, 91); b.set_ylim(0.47, 0.88)
b.set_xticks([55, 60, 65, 70, 75, 80])
b.spines["bottom"].set_bounds(53.5, 81)
b.set_xlabel("Spike threshold (stress score, 0–100)")
b.set_ylabel("AUC (LOSO)")
b.set_title("Adding wearables lowers AUC at every threshold")
b.text(-0.17, 1.02, "b", transform=b.transAxes, fontweight="bold", fontsize=9)

fig.savefig(OUT, dpi=400)
print("wrote", OUT)
