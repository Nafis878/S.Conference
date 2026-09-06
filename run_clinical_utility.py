"""
Threshold sensitivity and decision-curve analysis.

Two reviewer objections are answered here.

THRESHOLD SENSITIVITY. The spike task defines a "high stress" day as >= 67 on a
0-100 scale, which is the upper tertile boundary and is otherwise arbitrary. If
the conclusions moved with the cut point they would be an artifact of it, so the
whole comparison is re-run across 55-80 and reported as a curve.

DECISION-CURVE ANALYSIS. AUC and average precision say nothing about whether
acting on a model is worthwhile. DCA (Vickers & Elkin, 2006) computes net
benefit,

    NB = TP/n - FP/n * pt/(1-pt),

where pt is the probability threshold at which a decision-maker judges follow-up
worth its cost. A model is useful only where its curve sits above both
"intervene on nobody" (NB = 0) and "intervene on everybody". At a 7.7% base rate
that is a demanding test, and it is the one a wellbeing service would actually
apply before deploying anything.
"""
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import clinical_tasks as ct
import data_loader as dl
import feature_engineering as fe
import harp as H
from utils import (Config, MODEL_DIR, PALETTE, save_fig, save_table,
                   select_features, set_plot_style, set_seed, setup_logging)

log = logging.getLogger("ssaqs.utility")
SEED = 42


def lr_pipe():
    return Pipeline([("s", StandardScaler()),
                     ("m", LogisticRegression(penalty="l2", C=1.0, max_iter=3000,
                                              random_state=SEED))])


def rf_pipe():
    return Pipeline([("s", StandardScaler()),
                     ("m", RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                  random_state=SEED, n_jobs=-1))])


def loso_scores(df, task_pos, y, feats, users, cut, make_pipe):
    """LOSO out-of-fold probabilities plus the parameter-free geometry score."""
    pos_of = {p: k for k, p in enumerate(task_pos)}
    p_model = np.full(len(y), np.nan)
    p_geo = np.full(len(y), np.nan)
    X = df[feats].values
    for te_u in np.unique(users):
        te_rows = [p for p in task_pos if users[p] == te_u]
        tr_rows = [p for p in task_pos if users[p] != te_u]
        if not te_rows:
            continue
        ti = [pos_of[p] for p in te_rows]
        si = [pos_of[p] for p in tr_rows]
        trm = users != te_u
        mu_pop, phi_pop = H.population_priors(df[trm], "self_stress")
        sig_pop = H.fit_population_scale(df[trm], mu_pop, phi_pop)
        geo = H.add_geometry(df, mu_pop, phi_pop, sig_pop, cut, "above")
        p_geo[ti] = geo["harp_p_cross"].values[te_rows]
        if len(np.unique(y[si])) < 2:
            p_model[ti] = float(y[si].mean())
            continue
        m = make_pipe()
        m.fit(X[tr_rows], y[si])
        p_model[ti] = m.predict_proba(X[te_rows])[:, 1]
    base = float(np.nanmean(y))
    return np.nan_to_num(p_model, nan=base), np.nan_to_num(p_geo, nan=base)


# ---------------------------------------------------------------------------
# Decision-curve analysis
# ---------------------------------------------------------------------------
def net_benefit(y, p, thresholds):
    """Net benefit of acting on p >= pt, for each pt."""
    y = np.asarray(y)
    n = len(y)
    out = []
    for pt in thresholds:
        flag = p >= pt
        tp = float(np.sum(flag & (y == 1)))
        fp = float(np.sum(flag & (y == 0)))
        out.append(tp / n - (fp / n) * (pt / (1 - pt)))
    return np.array(out)


def treat_all(y, thresholds):
    """Net benefit of intervening on everyone."""
    prev = float(np.mean(y))
    return np.array([prev - (1 - prev) * (pt / (1 - pt)) for pt in thresholds])


def main():
    setup_logging(logfile="clinical_utility.log")
    set_seed(SEED)
    set_plot_style()
    cfg = Config()

    df, fc = fe.build_features(dl.make_targets(dl.build_dataset(cfg), cfg), cfg,
                               save=False)
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    SR = select_features(fc, "self_report")
    MM = select_features(fc, "multimodal")
    WE = select_features(fc, "wearable")
    users = df["user_id"].values

    # ---------------- threshold sensitivity -------------------------------
    log.info("=" * 72)
    log.info("THRESHOLD SENSITIVITY: does the conclusion depend on the cut point?")
    log.info("=" * 72)
    rows = []
    store = {}
    for cut in (55.0, 60.0, 65.0, 67.0, 70.0, 75.0, 80.0):
        sub = df[df["self_stress"] < cut]
        y = (sub["next_stress"] >= cut).astype(int).values
        task_pos = df.index.get_indexer(sub.index)
        if y.sum() < 25 or len(np.unique(users[task_pos])) < 8:
            log.info("  cut=%.0f skipped (only %d positives)", cut, int(y.sum()))
            continue
        p_sr, p_geo = loso_scores(df, task_pos, y, SR, users, cut, lr_pipe)
        p_mm, _ = loso_scores(df, task_pos, y, MM, users, cut, lr_pipe)
        p_we, _ = loso_scores(df, task_pos, y, WE, users, cut, rf_pipe)
        ens = 0.5 * p_sr + 0.5 * p_geo
        d = ct.delong_test(y, p_mm, p_sr)
        rec = {
            "cut": cut, "n": len(y), "n_positive": int(y.sum()),
            "base_rate": round(float(y.mean()), 4),
            "auc_self_report": round(roc_auc_score(y, p_sr), 4),
            "auc_wearable": round(roc_auc_score(y, p_we), 4),
            "auc_multimodal": round(roc_auc_score(y, p_mm), 4),
            "auc_geometry": round(roc_auc_score(y, p_geo), 4),
            "auc_harpe": round(roc_auc_score(y, ens), 4),
            "multimodal_minus_selfreport": round(d["diff"], 4),
            "delong_p": round(d["p_value"], 5),
            "wearable_degrades": bool(d["diff"] < 0),
        }
        rows.append(rec)
        store[cut] = (y, p_sr, p_geo, p_mm, ens)
        log.info("  cut=%.0f n=%4d pos=%3d | self=%.3f wear=%.3f multi=%.3f "
                 "harpe=%.3f | multi-self=%+.4f p=%.4f",
                 cut, len(y), int(y.sum()), rec["auc_self_report"],
                 rec["auc_wearable"], rec["auc_multimodal"], rec["auc_harpe"],
                 d["diff"], d["p_value"])
    sens = pd.DataFrame(rows)
    save_table(sens, "table33_threshold_sensitivity")

    # ---------------- decision-curve analysis ------------------------------
    log.info("=" * 72)
    log.info("DECISION-CURVE ANALYSIS at the primary cut point (67)")
    log.info("=" * 72)
    y, p_sr, p_geo, p_mm, ens = store[67.0]
    ths = np.linspace(0.01, 0.50, 99)
    curves = {
        "Self-report (LR)": net_benefit(y, p_sr, ths),
        "Multimodal (LR)": net_benefit(y, p_mm, ths),
        "Geometry (0 params)": net_benefit(y, p_geo, ths),
        "HARP-E": net_benefit(y, ens, ths),
    }
    all_nb = treat_all(y, ths)
    dca = pd.DataFrame({"threshold_probability": ths, "treat_all": all_nb,
                        "treat_none": np.zeros_like(ths), **curves}).round(5)
    save_table(dca, "table34_decision_curve")

    # Range over which each model beats both default strategies
    log.info("useful range (net benefit above both 'treat all' and 'treat none'):")
    ranges = []
    for k, v in curves.items():
        better = (v > all_nb) & (v > 0)
        if better.any():
            lo, hi = ths[better].min(), ths[better].max()
            log.info("  %-22s pt in [%.2f, %.2f]  max NB=%.4f", k, lo, hi, v.max())
        else:
            lo = hi = np.nan
            log.info("  %-22s never beats both defaults", k)
        ranges.append({"model": k, "useful_pt_low": round(lo, 3) if np.isfinite(lo) else np.nan,
                       "useful_pt_high": round(hi, 3) if np.isfinite(hi) else np.nan,
                       "max_net_benefit": round(float(v.max()), 5),
                       "nb_at_pt_0.10": round(float(np.interp(0.10, ths, v)), 5),
                       "nb_at_pt_0.20": round(float(np.interp(0.20, ths, v)), 5)})
    save_table(pd.DataFrame(ranges), "table35_decision_curve_ranges")

    # ---------------- figures ---------------------------------------------
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    ax = axes[0]
    for col, colour, lab in (("auc_self_report", PALETTE["Self-Report"], "Self-report"),
                             ("auc_multimodal", PALETTE["Cross-Modal"], "Multimodal"),
                             ("auc_wearable", PALETTE["Wearable"], "Wearable only"),
                             ("auc_harpe", "#2E7D32", "HARP-E")):
        ax.plot(sens["cut"], sens[col], "o-", color=colour, lw=2, ms=7, label=lab)
    ax.axhline(0.5, color="#8C1D40", ls="--", lw=1.6, label="Persistence / chance")
    ax.axvline(67, color="#999999", ls=":", lw=1.5)
    ax.text(67.3, 0.46, "primary\ncut point", fontsize=9, color="#666666")
    ax.set_xlabel("High-stress threshold on the 0-100 scale")
    ax.set_ylabel("AUC (pooled LOSO)")
    ax.set_title("Threshold sensitivity: the ordering never changes")
    ax.legend(frameon=False, fontsize=10, loc="lower left")
    ax.set_ylim(0.4, 0.95)

    ax = axes[1]
    ax.plot(ths, all_nb, color="#999999", lw=2, ls="--", label="Intervene on everyone")
    ax.axhline(0, color="#444444", lw=1.6, ls=":", label="Intervene on nobody")
    for (k, v), colour in zip(curves.items(),
                              [PALETTE["Self-Report"], PALETTE["Cross-Modal"],
                               "#8C1D40", "#2E7D32"]):
        ax.plot(ths, v, lw=2.2, color=colour, label=k)
    ax.set_xlabel("Threshold probability (cost of a missed spike vs a wasted follow-up)")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision-curve analysis (spike onset, base rate 7.7%)")
    ax.set_xlim(0.01, 0.40)
    ax.set_ylim(-0.02, max(0.03, float(np.max([v.max() for v in curves.values()])) * 1.25))
    ax.legend(frameon=False, fontsize=9.5)
    fig.suptitle("Clinical utility and robustness to the threshold choice", y=1.02,
                 fontsize=14)
    save_fig(fig, "fig31_threshold_sensitivity_and_dca")

    print("\n=== THRESHOLD SENSITIVITY ===")
    print(sens.to_string(index=False))
    print("\n=== DECISION-CURVE USEFUL RANGES ===")
    print(pd.DataFrame(ranges).to_string(index=False))
    print("\nUTILITY_DONE")


if __name__ == "__main__":
    main()
