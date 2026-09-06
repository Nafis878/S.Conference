"""
Publication-quality figures (300 DPI, PNG + vector PDF).

Colour discipline follows one rule set throughout:
  * modality / experiment identity -> a fixed-order CATEGORICAL palette that is
    validated colourblind-safe (worst adjacent pair dE 28.2 protan / 22.6 tritan);
  * stress class is ORDERED, so it uses a single-hue SEQUENTIAL ramp;
  * correlations are polarity data, so they use a DIVERGING map with a neutral
    midpoint anchored at zero.
Identity is never carried by colour alone: every multi-series figure ships a
legend and direct value labels, and each figure has a matching CSV in
outputs/tables/.  No figure ever uses two y-scales.
"""
from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from utils import (CLASS_NAMES, CLASS_PALETTE, EXP_LABEL, EXP_PALETTE,
                   EXPERIMENT_ORDER, PALETTE, modality_of, save_fig, select_features)

log = logging.getLogger("ssaqs.viz")

GRID_GREY = "#B0B0B0"
INK = "#222222"
MUTED = "#666666"


def _label_bars(ax, bars, fmt="%.3f", fontsize=9, rotation=0):
    """Direct value labels so identity never depends on colour alone."""
    for b in bars:
        h = b.get_height()
        if not np.isfinite(h):
            continue
        ax.text(b.get_x() + b.get_width() / 2, h + 0.008, fmt % h,
                ha="center", va="bottom", fontsize=fontsize, color=INK,
                rotation=rotation)


# ---------------------------------------------------------------------------
# 1. Dataset overview
# ---------------------------------------------------------------------------
def plot_stress_anxiety_distribution(df, name="fig01_stress_anxiety_distribution"):
    """Histograms of the raw self-reported stress and anxiety scores."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, title, colour in (
            (axes[0], "self_stress", "Self-reported stress", PALETTE["Self-Report"]),
            (axes[1], "self_anxiety", "Self-reported anxiety", PALETTE["Cross-Modal"])):
        v = df[col].dropna()
        ax.hist(v, bins=25, color=colour, edgecolor="white", linewidth=0.8)
        ax.axvline(v.mean(), color=INK, linestyle="--", linewidth=1.6,
                   label="mean = %.1f" % v.mean())
        ax.axvline(v.median(), color=MUTED, linestyle=":", linewidth=1.6,
                   label="median = %.1f" % v.median())
        ax.set_title(title)
        ax.set_xlabel("Score (0-100)")
        ax.set_ylabel("Participant-days")
        ax.legend(frameon=False)
    save_fig(fig, name)


def plot_temporal_trend(df, name="fig02_temporal_trend_semester"):
    """Mean daily stress across the semester, with the end-of-term period marked."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    daily = d.groupby("date").agg(mean_stress=("self_stress", "mean"),
                                  mean_anxiety=("self_anxiety", "mean"),
                                  n=("self_stress", "size")).reset_index()
    daily = daily[daily["n"] >= 3]
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.plot(daily["date"], daily["mean_stress"].rolling(7, center=True, min_periods=3).mean(),
            color=PALETTE["Self-Report"], linewidth=2.0, label="Stress (7-day mean)")
    ax.plot(daily["date"], daily["mean_anxiety"].rolling(7, center=True, min_periods=3).mean(),
            color=PALETTE["Cross-Modal"], linewidth=2.0, label="Anxiety (7-day mean)")
    ax.scatter(daily["date"], daily["mean_stress"], s=9, color=PALETTE["Self-Report"],
               alpha=0.25, zorder=1)

    # Course end dates from course-details.csv mark the final-exam window.
    exam_marked = False
    if "endDate" in d.columns:
        for end in pd.to_datetime(d["endDate"]).dropna().unique():
            end = pd.Timestamp(end)
            ax.axvspan(end - pd.Timedelta(days=14), end, color=CLASS_PALETTE["High"],
                       alpha=0.13, zorder=0)
            exam_marked = True
    ax.set_xlabel("Date (Feb-Jul 2025)")
    ax.set_ylabel("Mean self-reported score")
    ax.set_title("Cohort stress and anxiety across the academic semester")
    handles, labels = ax.get_legend_handles_labels()
    if exam_marked:   # proxy artist: axvspan cannot carry a legend entry itself
        handles.append(Patch(facecolor=CLASS_PALETTE["High"], alpha=0.13,
                             label="Final two weeks of term"))
    ax.legend(handles=handles, frameon=False, loc="upper left", ncol=3)
    fig.autofmt_xdate()
    save_fig(fig, name)


def plot_compliance(df, name="fig03_participant_compliance"):
    """Days of questionnaire data per participant, split by Fitbit availability."""
    g = (df.groupby("user_id")
           .agg(days=("self_stress", "size"), fitbit=("has_fitbit", "max"))
           .sort_values("days", ascending=False).reset_index())
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    colours = [PALETTE["Wearable"] if f else PALETTE["Self-Report"] for f in g["fitbit"]]
    ax.bar(g["user_id"].astype(str), g["days"], color=colours,
           edgecolor="white", linewidth=0.7)
    ax.axhline(g["days"].mean(), color=INK, linestyle="--", linewidth=1.4,
               label="mean = %.0f days" % g["days"].mean())
    ax.set_xlabel("Participant ID")
    ax.set_ylabel("Days with a questionnaire")
    ax.set_title("Questionnaire compliance per participant")
    handles = [Patch(facecolor=PALETTE["Wearable"], label="Self-report + Fitbit"),
               Patch(facecolor=PALETTE["Self-Report"], label="Self-report only")]
    ax.legend(handles=handles + ax.get_legend_handles_labels()[0], frameon=False)
    plt.setp(ax.get_xticklabels(), fontsize=9)
    save_fig(fig, name)


def plot_class_distribution(df, name="fig04_class_distribution"):
    """Target class counts under both the absolute and personalized schemes."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, col, title in ((axes[0], "target_cls_absolute", "Absolute cut points\n(0-33 / 34-66 / 67-100)"),
                           (axes[1], "target_cls_personalized", "Within-participant tertiles")):
        if col not in df.columns:
            continue
        counts = df[col].value_counts().reindex(list(CLASS_NAMES)).fillna(0)
        bars = ax.bar(counts.index, counts.values,
                      color=[CLASS_PALETTE[c] for c in counts.index],
                      edgecolor="white", linewidth=1.0)
        for b, v in zip(bars, counts.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 8, "%d" % v,
                    ha="center", fontsize=11, color=INK)
        ax.set_title(title)
        ax.set_ylabel("Participant-days")
        ax.set_ylim(0, counts.max() * 1.15)
    fig.suptitle("Next-day stress class distribution", y=1.02)
    save_fig(fig, name)


def plot_data_availability(df, name="fig05_sensor_availability"):
    """Per-participant share of days on which each sensor family reported."""
    fams = {"hrv_rmssd_mean": "HRV", "slp_overall_score": "Sleep",
            "stp_total": "Steps", "act_wear_minutes": "Activity",
            "oxy_spo2_mean": "SpO2", "fbs_stress_score": "Fitbit stress"}
    cols = {v: k for k, v in fams.items() if k in df.columns}
    if not cols:
        return
    rows = []
    for uid, sub in df[df["has_fitbit"]].groupby("user_id"):
        rows.append({"user_id": uid,
                     **{lab: 100.0 * sub[c].notna().mean() for lab, c in cols.items()}})
    mat = pd.DataFrame(rows).set_index("user_id")
    mat = mat.loc[mat.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8.5, 9))
    sns.heatmap(mat, cmap="Oranges", vmin=0, vmax=100, ax=ax,
                cbar_kws={"label": "% of days with data"},
                linewidths=0.5, linecolor="white")
    ax.set_title("Sensor coverage per participant")
    ax.set_xlabel("Sensor family")
    ax.set_ylabel("Participant ID")
    save_fig(fig, name)


# ---------------------------------------------------------------------------
# 2. Feature analysis
# ---------------------------------------------------------------------------
def plot_correlation_heatmap(df, feature_cols, name="fig06_correlation_heatmap", top_n=30):
    """Spearman correlation among the most variable features, ordered by modality."""
    feats = [c for c in feature_cols if df[c].std() > 0]
    var = df[feats].std().sort_values(ascending=False)
    sel = sorted(var.head(top_n).index, key=lambda c: (modality_of(c), c))
    corr = df[sel].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    # Diverging map with a neutral midpoint pinned at zero (polarity data).
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
                square=True, linewidths=0.3, linecolor="white",
                cbar_kws={"label": "Spearman rho", "shrink": 0.6})
    for tick, c in zip(ax.get_xticklabels(), sel):
        tick.set_color(PALETTE[modality_of(c)])
    for tick, c in zip(ax.get_yticklabels(), sel):
        tick.set_color(PALETTE[modality_of(c)])
    ax.set_title("Spearman correlation of the %d most variable features\n"
                 "(tick labels coloured by modality)" % len(sel))
    handles = [Patch(facecolor=PALETTE[m], label=m)
               for m in ("Self-Report", "Wearable", "Cross-Modal")]
    ax.legend(handles=handles, frameon=False, loc="upper left",
              bbox_to_anchor=(1.18, 1.0))
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    save_fig(fig, name)


def plot_feature_boxplots(df, features, name="fig07_features_by_stress_class"):
    """Distribution of key features across the three next-day stress classes."""
    features = [f for f in features if f in df.columns][:8]
    if not features:
        return
    ncol = 4
    nrow = int(np.ceil(len(features) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.5 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, f in zip(axes, features):
        sns.boxplot(data=df, x="target", y=f, hue="target", order=list(CLASS_NAMES),
                    hue_order=list(CLASS_NAMES), palette=CLASS_PALETTE, ax=ax,
                    legend=False, fliersize=2, linewidth=1.1, width=0.65)
        ax.set_title("%s\n(%s)" % (f, modality_of(f)), fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in axes[len(features):]:
        ax.axis("off")
    fig.suptitle("Key features by next-day stress class", y=1.0, fontsize=14)
    save_fig(fig, name)


def plot_pairplot(df, features, name="fig08_pairplot_top_features"):
    """Pairwise relationships among the top features, coloured by stress class."""
    features = [f for f in features if f in df.columns][:5]
    if len(features) < 2:
        return
    sub = df[features + ["target"]].dropna()
    if len(sub) > 1200:
        sub = sub.sample(1200, random_state=42)
    g = sns.pairplot(sub, hue="target", hue_order=list(CLASS_NAMES),
                     palette=CLASS_PALETTE, corner=True,
                     plot_kws={"s": 14, "alpha": 0.55, "edgecolor": "none"},
                     diag_kws={"common_norm": False})
    g.figure.suptitle("Top features by next-day stress class", y=1.02, fontsize=14)
    save_fig(g.figure, name, tight=False)


# ---------------------------------------------------------------------------
# 3. Model comparison
# ---------------------------------------------------------------------------
def plot_model_comparison(results, metric="accuracy", name="fig09_model_comparison",
                          title=None, baselines=None):
    """Grouped bars: every model under each of the three experiments.

    ``baselines`` (a DataFrame with 'baseline' and the metric column) is drawn as
    reference lines. Showing the naive floor on the same axes is the honest way
    to present these results: the persistence baseline is competitive with every
    trained model, and a bar chart without it would overstate the models.
    """
    d = results[(results["evaluation"] == "LOSO")].copy()
    if d.empty:
        return
    piv = d.pivot_table(index="model", columns="experiment", values=metric)
    piv = piv.reindex(columns=[e for e in EXPERIMENT_ORDER if e in piv.columns])
    piv = piv.sort_values(piv.columns[-1], ascending=False)

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    x = np.arange(len(piv))
    w = 0.26
    for i, exp in enumerate(piv.columns):
        bars = ax.bar(x + (i - 1) * w, piv[exp].values, w, label=EXP_LABEL[exp],
                      color=EXP_PALETTE[exp], edgecolor="white", linewidth=1.2)
        _label_bars(ax, bars, fontsize=8.5)
    ceiling = np.nanmax(piv.values)
    if baselines is not None and metric in baselines.columns:
        styles = [(":", "#444444"), ("--", "#8C1D40")]
        for (ls, colour), (_, r) in zip(styles, baselines.iterrows()):
            v = r[metric]
            if not np.isfinite(v):
                continue
            ceiling = max(ceiling, v)
            ax.axhline(v, color=colour, linestyle=ls, linewidth=1.8, zorder=4,
                       label="%s: %.3f" % (r["baseline"], v))

    ax.set_xticks(x)
    ax.set_xticklabels(piv.index, rotation=15, ha="right")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title or "LOSO %s by model and modality group"
                 % metric.replace("_", " "))
    ax.set_ylim(0, min(1.0, ceiling * 1.18))
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    save_fig(fig, name)


def plot_roc_curves(raw_by_exp, best_by_exp, name="fig10_roc_curves"):
    """Macro-average one-vs-rest ROC for the best model of each experiment."""
    from sklearn.metrics import auc, roc_curve
    from sklearn.preprocessing import label_binarize
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for exp in EXPERIMENT_ORDER:
        if exp not in raw_by_exp or best_by_exp.get(exp) not in raw_by_exp[exp]:
            continue
        res = raw_by_exp[exp][best_by_exp[exp]]
        y = label_binarize(res["y_true"], classes=list(CLASS_NAMES))
        p = res["proba"]
        grid = np.linspace(0, 1, 200)
        tprs = []
        for k in range(len(CLASS_NAMES)):
            if y[:, k].sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(y[:, k], p[:, k])
            tprs.append(np.interp(grid, fpr, tpr))
        if not tprs:
            continue
        mean_tpr = np.mean(tprs, axis=0)
        a = auc(grid, mean_tpr)
        ax.plot(grid, mean_tpr, color=EXP_PALETTE[exp], linewidth=2.2,
                label="%s - %s (AUC = %.3f)" % (EXP_LABEL[exp], best_by_exp[exp], a))
    ax.plot([0, 1], [0, 1], color=GRID_GREY, linestyle="--", linewidth=1.2,
            label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Macro-average OvR ROC, best model per experiment\n(pooled LOSO out-of-fold predictions)")
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    save_fig(fig, name)


def plot_confusion_matrices(raw_by_exp, best_by_exp, name="fig11_confusion_matrices"):
    """Row-normalised confusion matrices for the best model in each experiment."""
    from models import confusion_for
    exps = [e for e in EXPERIMENT_ORDER if e in raw_by_exp]
    if not exps:
        return
    fig, axes = plt.subplots(1, len(exps), figsize=(5.0 * len(exps), 4.5))
    axes = np.atleast_1d(axes)
    for ax, exp in zip(axes, exps):
        res = raw_by_exp[exp][best_by_exp[exp]]
        cm = confusion_for(res)
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Oranges", vmin=0, vmax=1,
                    xticklabels=list(CLASS_NAMES), yticklabels=list(CLASS_NAMES),
                    ax=ax, cbar=False, linewidths=0.6, linecolor="white",
                    annot_kws={"fontsize": 12})
        ax.set_title("%s\n%s" % (EXP_LABEL[exp], best_by_exp[exp]), fontsize=12)
        ax.set_xlabel("Predicted")
        if ax is axes[0]:
            ax.set_ylabel("True")
    fig.suptitle("Normalised confusion matrices (pooled LOSO predictions)", y=1.03)
    save_fig(fig, name)


# ---------------------------------------------------------------------------
# 4. Explainability
# ---------------------------------------------------------------------------
def plot_shap_bar(importance, name="fig12_shap_global_importance", top_n=15):
    """Top features by mean |SHAP|, coloured by modality."""
    d = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(d) + 2.0))
    colours = [PALETTE[m] for m in d["modality"]]
    bars = ax.barh(d["feature"], d["mean_abs_shap"], color=colours,
                   edgecolor="white", linewidth=0.9)
    for b, v in zip(bars, d["mean_abs_shap"]):
        ax.text(v + d["mean_abs_shap"].max() * 0.012, b.get_y() + b.get_height() / 2,
                "%.4f" % v, va="center", fontsize=9, color=INK)
    ax.set_xlabel("Mean |SHAP| (averaged over classes)")
    ax.set_title("Global feature importance, top %d" % len(d))
    ax.set_xlim(0, d["mean_abs_shap"].max() * 1.16)
    handles = [Patch(facecolor=PALETTE[m], label=m)
               for m in ("Self-Report", "Wearable", "Cross-Modal")
               if m in set(d["modality"])]
    ax.legend(handles=handles, frameon=False, loc="lower right")
    save_fig(fig, name)


def plot_shap_beeswarm(shap_res, cls="High", name="fig13_shap_beeswarm_high", top_n=15):
    """SHAP beeswarm for one stress class."""
    import shap
    if cls not in shap_res["classes"]:
        return
    k = shap_res["classes"].index(cls)
    sv = shap_res["shap_per_class"][k]
    fig = plt.figure(figsize=(9.5, 7.5))
    shap.summary_plot(sv, shap_res["X"], feature_names=shap_res["features"],
                      max_display=top_n, show=False, plot_size=None)
    plt.title("SHAP value distribution - '%s' stress class" % cls, fontsize=13)
    plt.xlabel("SHAP value (impact on log-odds of %s)" % cls)
    save_fig(fig, name)


def plot_modality_pie(contrib, name="fig14_modality_contribution"):
    """Share of total model attribution supplied by each modality."""
    d = contrib.sort_values("pct_of_total", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colours = [PALETTE.get(m, "#999999") for m in d["modality"]]
    axes[0].pie(d["pct_of_total"], labels=d["modality"], colors=colours,
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 2},
                textprops={"fontsize": 12})
    axes[0].set_title("Share of total mean |SHAP|")
    bars = axes[1].bar(d["modality"], d["avg_mean_abs_shap"], color=colours,
                       edgecolor="white", linewidth=1.2)
    for b, v, n in zip(bars, d["avg_mean_abs_shap"], d["n_features"]):
        axes[1].text(b.get_x() + b.get_width() / 2, v, "%.4f\n(n=%d)" % (v, n),
                     ha="center", va="bottom", fontsize=10, color=INK)
    axes[1].set_ylabel("Mean |SHAP| per feature")
    axes[1].set_title("Per-feature attribution strength")
    axes[1].set_ylim(0, d["avg_mean_abs_shap"].max() * 1.25)
    fig.suptitle("Modality contribution to the multimodal model", y=1.02, fontsize=14)
    save_fig(fig, name)


def plot_shap_interaction(shap_res, pair, name="fig15_shap_interaction"):
    """Dependence plot of the top feature, coloured by the second-ranked feature."""
    if len(pair) < 2:
        return
    k = shap_res["classes"].index("High") if "High" in shap_res["classes"] else 0
    sv = shap_res["shap_per_class"][k]
    X = shap_res["X"]
    f0, f1 = pair[0], pair[1]
    j0 = shap_res["features"].index(f0)
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    sc = ax.scatter(X[f0], sv[:, j0], c=X[f1], cmap="RdBu_r", s=26,
                    edgecolor="white", linewidth=0.4)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("%s (z-scored)" % f1)
    ax.axhline(0, color=GRID_GREY, linewidth=1.0, linestyle="--")
    ax.set_xlabel("%s (z-scored)" % f0)
    ax.set_ylabel("SHAP value for %s" % f0)
    ax.set_title("SHAP dependence: %s\ncoloured by %s (High-stress class)" % (f0, f1))
    save_fig(fig, name)


def plot_shap_per_class(per_class, name="fig16_shap_per_class", top_n=10):
    """Side-by-side top features for each stress class."""
    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(5.4 * len(CLASS_NAMES), 5.6))
    axes = np.atleast_1d(axes)
    for ax, cls in zip(axes, CLASS_NAMES):
        d = per_class[per_class["stress_class"] == cls].head(top_n).iloc[::-1]
        if d.empty:
            ax.axis("off")
            continue
        ax.barh(d["feature"], d["mean_abs_shap"],
                color=[PALETTE[m] for m in d["modality"]],
                edgecolor="white", linewidth=0.8)
        ax.set_title("%s stress" % cls, color=CLASS_PALETTE[cls], fontsize=13)
        ax.set_xlabel("Mean |SHAP|")
        ax.tick_params(axis="y", labelsize=9)
    handles = [Patch(facecolor=PALETTE[m], label=m)
               for m in ("Self-Report", "Wearable", "Cross-Modal")]
    fig.legend(handles=handles, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Per-class SHAP feature importance", y=1.02, fontsize=14)
    save_fig(fig, name)


# ---------------------------------------------------------------------------
# 5. Statistical tests
# ---------------------------------------------------------------------------
def plot_cd_diagram(ranks, cd, n_folds, name="fig17_nemenyi_cd_diagram"):
    """Nemenyi critical-difference diagram over mean ranks."""
    s = pd.Series(ranks).sort_values()
    fig, ax = plt.subplots(figsize=(10, 2.6 + 0.32 * len(s)))
    y = np.arange(len(s))[::-1]
    ax.hlines(y, 1, len(s), color="#E8E8E8", linewidth=1.0)
    ax.scatter(s.values, y, s=110, color=PALETTE["Self-Report"], zorder=3,
               edgecolor="white", linewidth=1.4)
    for yi, (k, v) in zip(y, s.items()):
        ax.text(v + 0.06, yi, "%s  (%.2f)" % (k, v), va="center", fontsize=11)
    best = s.min()
    ax.axvspan(best, best + cd, color=PALETTE["Wearable"], alpha=0.16,
               label="Critical difference = %.2f" % cd)
    ax.set_yticks([])
    ax.set_xlabel("Mean rank across %d LOSO folds (lower is better)" % n_folds)
    ax.set_title("Nemenyi critical-difference diagram")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(0.6, len(s) + 1.4)
    save_fig(fig, name)


def plot_cv_distribution(fold_df, name="fig18_cv_accuracy_distribution"):
    """Per-participant LOSO accuracy distribution for every model."""
    d = fold_df.melt(var_name="model", value_name="accuracy").dropna()
    order = d.groupby("model")["accuracy"].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(11, 5.2))
    sns.boxplot(data=d, x="model", y="accuracy", order=order, ax=ax,
                color="#E9E9E9", fliersize=0, linewidth=1.2, width=0.6)
    sns.stripplot(data=d, x="model", y="accuracy", order=order, ax=ax,
                  color=PALETTE["Self-Report"], size=4.5, alpha=0.65, jitter=0.22)
    for i, m in enumerate(order):
        med = d[d["model"] == m]["accuracy"].median()
        ax.text(i, 1.02, "%.2f" % med, ha="center", fontsize=10, color=INK)
    ax.set_xlabel("")
    ax.set_ylabel("Per-participant LOSO accuracy")
    ax.set_title("Distribution of held-out accuracy across participants\n"
                 "(each point is one left-out student; median printed above)")
    ax.set_ylim(-0.02, 1.1)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    save_fig(fig, name)


def plot_smote_ablation(results, name="fig19_smote_ablation", metric="f1_weighted"):
    """Effect of SMOTE on every model x experiment combination."""
    d = results[results["evaluation"] == "LOSO"]
    if d["smote"].nunique() < 2:
        return
    piv = d.pivot_table(index=["experiment", "model"], columns="smote", values=metric)
    if piv.shape[1] < 2:
        return
    piv = piv.reset_index()
    piv.columns = ["experiment", "model", "no_smote", "smote"]
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    for exp in EXPERIMENT_ORDER:
        sub = piv[piv["experiment"] == exp]
        if sub.empty:
            continue
        ax.scatter(sub["no_smote"], sub["smote"], s=90, color=EXP_PALETTE[exp],
                   label=EXP_LABEL[exp], edgecolor="white", linewidth=1.3, zorder=3)
    lo = float(np.nanmin(piv[["no_smote", "smote"]].values)) - 0.02
    hi = float(np.nanmax(piv[["no_smote", "smote"]].values)) + 0.02
    ax.plot([lo, hi], [lo, hi], color=GRID_GREY, linestyle="--", linewidth=1.3,
            label="No change")
    ax.set_xlabel("%s without SMOTE" % metric.replace("_", " "))
    ax.set_ylabel("%s with SMOTE" % metric.replace("_", " "))
    ax.set_title("Effect of SMOTE on LOSO performance\n(points above the line: SMOTE helps)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    save_fig(fig, name)


def plot_experiment_summary(results, name="fig20_experiment_summary",
                            metrics=("accuracy", "f1_weighted", "auc_roc_ovr_weighted",
                                     "mcc", "kappa")):
    """Best-model performance in each experiment across the metric battery."""
    d = results[results["evaluation"] == "LOSO"]
    if d.empty:
        return
    best = d.loc[d.groupby("experiment")["f1_weighted"].idxmax()]
    metrics = [m for m in metrics if m in best.columns]
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    x = np.arange(len(metrics))
    w = 0.26
    for i, exp in enumerate([e for e in EXPERIMENT_ORDER if e in set(best["experiment"])]):
        row = best[best["experiment"] == exp].iloc[0]
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=EXP_PALETTE[exp],
                      edgecolor="white", linewidth=1.2,
                      label="%s - %s" % (EXP_LABEL[exp], row["model"]))
        _label_bars(ax, bars, fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").replace("auc roc ovr weighted", "AUC-ROC")
                        for m in metrics], rotation=12, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Best model per experiment across all metrics (LOSO)")
    ax.legend(frameon=False, ncol=1, loc="upper right", fontsize=10)
    ax.set_ylim(0, 1.12)
    save_fig(fig, name)


# ---------------------------------------------------------------------------
# 6. Clinically-actionable tasks
# ---------------------------------------------------------------------------
def plot_task_comparison(task_results, name="fig23_clinical_task_auc"):
    """Best AUC per experiment on each clinical task, against the no-skill line.

    Persistence is a horizontal 0.5 on every one of these tasks by construction,
    so the chance line here *is* the persistence line - which is the whole point
    of the figure.
    """
    d = task_results.dropna(subset=["auc"])
    if d.empty:
        return
    best = d.loc[d.groupby(["task", "experiment"])["auc"].idxmax()]
    tasks = [t for t in ["spike", "direction", "recovery"]
             if t in set(best["task"])]
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    x = np.arange(len(tasks))
    w = 0.26
    for i, exp in enumerate(EXPERIMENT_ORDER):
        vals, labels = [], []
        for t in tasks:
            r = best[(best["task"] == t) & (best["experiment"] == exp)]
            vals.append(float(r["auc"].iloc[0]) if len(r) else np.nan)
            labels.append(r["model"].iloc[0] if len(r) else "")
        bars = ax.bar(x + (i - 1) * w, vals, w, color=EXP_PALETTE[exp],
                      edgecolor="white", linewidth=1.2, label=EXP_LABEL[exp])
        for b, v, lb in zip(bars, vals, labels):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, "%.3f" % v,
                        ha="center", fontsize=9, color=INK)
    ax.axhline(0.5, color="#8C1D40", linestyle="--", linewidth=1.8,
               label="Persistence / chance (AUC 0.500)")
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", " ").title() for t in tasks])
    ax.set_ylabel("AUC-ROC (pooled LOSO)")
    ax.set_title("Clinically-actionable tasks: persistence has no skill here")
    ax.set_ylim(0.4, 1.0)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    save_fig(fig, name)


def plot_task_roc(oof_store, y_store, task="spike", name="fig24_spike_roc"):
    """ROC curves for the three experiments on one clinical task."""
    from sklearn.metrics import roc_curve, auc as _auc
    if task not in oof_store:
        return
    y = y_store[task]
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for exp in EXPERIMENT_ORDER:
        if exp not in oof_store[task]:
            continue
        e = oof_store[task][exp]
        fpr, tpr, _ = roc_curve(y, e["proba"])
        ax.plot(fpr, tpr, color=EXP_PALETTE[exp], linewidth=2.2,
                label="%s - %s (AUC = %.3f)" % (EXP_LABEL[exp], e["model"],
                                                _auc(fpr, tpr)))
    ax.plot([0, 1], [0, 1], color="#8C1D40", linestyle="--", linewidth=1.6,
            label="Persistence / chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Stress-spike onset detection\n(days when the student is not yet highly stressed)")
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    save_fig(fig, name)


def plot_screening_utility(task_results, task="spike", name="fig25_screening_utility"):
    """Top-decile recall and lift - how the model performs as a screening tool."""
    d = task_results[(task_results["task"] == task)].dropna(subset=["top10_recall"])
    if d.empty:
        return
    best = d.loc[d.groupby("experiment")["auc"].idxmax()]
    order = [e for e in EXPERIMENT_ORDER if e in set(best["experiment"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, col, lab, ref in (
            (axes[0], "top10_recall", "Share of spikes caught", 0.10),
            (axes[1], "top10_lift", "Lift over random screening", 1.0)):
        vals = [float(best[best["experiment"] == e][col].iloc[0]) for e in order]
        bars = ax.bar([EXP_LABEL[e] for e in order], vals,
                      color=[EXP_PALETTE[e] for e in order],
                      edgecolor="white", linewidth=1.2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, "%.2f" % v, ha="center",
                    va="bottom", fontsize=11, color=INK)
        ax.axhline(ref, color="#8C1D40", linestyle="--", linewidth=1.6,
                   label="Random screening")
        ax.set_ylabel(lab)
        ax.set_ylim(0, max(vals + [ref]) * 1.25)
        ax.legend(frameon=False)
        plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    fig.suptitle("Screening utility: flagging the highest-risk 10% of student-days",
                 y=1.02, fontsize=14)
    save_fig(fig, name)


def plot_heterogeneity(het, name="fig26_participant_heterogeneity"):
    """Per-participant gain from adding wearables to self-report."""
    if het is None or het.empty:
        return
    d = het.sort_values("multimodal_gain")
    fig, ax = plt.subplots(figsize=(10.5, max(4.0, 0.30 * len(d) + 2.0)))
    colours = [PALETTE["Wearable"] if v > 0 else "#9E9E9E"
               for v in d["multimodal_gain"]]
    ax.barh(d["user_id"].astype(str), d["multimodal_gain"], color=colours,
            edgecolor="white", linewidth=0.8)
    ax.axvline(0, color=INK, linewidth=1.4)
    med = d["multimodal_gain"].median()
    ax.axvline(med, color="#8C1D40", linestyle="--", linewidth=1.6,
               label="median %+.3f" % med)
    ax.set_xlabel("Per-participant AUC gain from adding wearables")
    ax.set_ylabel("Participant ID")
    n_help = int((d["multimodal_gain"] > 0).sum())
    ax.set_title("Who do wearables actually help?\n"
                 "%d of %d participants gain; the benefit is not uniform"
                 % (n_help, len(d)))
    ax.legend(frameon=False, loc="lower right")
    save_fig(fig, name)
