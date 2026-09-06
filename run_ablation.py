"""
Baseline breakdown, complementarity analysis and stacked ensembling.

Structured in four parts:

  A  LEVEL-0 SWEEP        every model x every feature group on the spike task,
                          retaining all out-of-fold predictions.
  B  BASELINE BREAKDOWN   per-model metrics, error-correlation structure, an
                          oracle bound on what any combiner could gain, and a
                          leave-one-family-out feature ablation.
  C  STACKING             a nested-CV meta-learner over the level-0 predictions,
                          i.e. the "take inputs from the other models" step.
  D  STATISTICS           DeLong plus bootstrap CIs, read against the power bound
                          established in table23.

The spike task is the target throughout: the level task has no headroom (day-to-day
correlation 0.598 means persistence already extracts nearly all of it), whereas
spike onset is where persistence has no skill and a better model can still matter.

SMOTE is off. On a 7.7%-base-rate ranking problem it degraded every metric that
matters, and it distorts exactly the probability calibration a stacker consumes.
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
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import clinical_tasks as ct
import data_loader as dl
import feature_engineering as fe
import harp as H
from utils import (Config, MODEL_DIR, save_table, select_features, set_plot_style,
                   set_seed, setup_logging)

log = logging.getLogger("ssaqs.ablation")

CUT, DIRECTION = 67.0, "above"
SEED = 42


# ---------------------------------------------------------------------------
# Level-0 model zoo (fast, complementary; SVM/MLP included for the breakdown
# only, since the nested stack cannot afford them)
# ---------------------------------------------------------------------------
def level0_models(seed=SEED, fast_only=False):
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    m = {
        "LogisticRegression": LogisticRegression(penalty="l2", C=1.0, max_iter=3000,
                                                 random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                               random_state=seed, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                   min_child_samples=25, subsample=0.85,
                                   subsample_freq=1, colsample_bytree=0.7,
                                   reg_lambda=5.0, random_state=seed, n_jobs=1,
                                   verbose=-1),
        "XGBoost": XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=3,
                                 subsample=0.85, colsample_bytree=0.7,
                                 reg_lambda=5.0, random_state=seed, n_jobs=1,
                                 tree_method="hist", eval_metric="logloss"),
    }
    if fast_only:
        return m
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    m["SVM-RBF"] = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                       random_state=seed)
    m["MLP"] = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600,
                             early_stopping=True, random_state=seed)
    return m


def make_pipe(model):
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def fit_predict(model, Xtr, ytr, Xte):
    """Fit one level-0 model and return positive-class probabilities."""
    if len(np.unique(ytr)) < 2:
        return np.full(len(Xte), float(ytr.mean()))
    p = make_pipe(model)
    p.fit(Xtr, ytr)
    return p.predict_proba(Xte)[:, 1]


# ---------------------------------------------------------------------------
# Geometry (parameter-free, needs no inner CV)
# ---------------------------------------------------------------------------
def geometry_scores(df_full, task_pos, users, test_user):
    """Personalised crossing probability, priors from training participants only."""
    trm = users != test_user
    mu_pop, phi_pop = H.population_priors(df_full[trm], "self_stress")
    sig_pop = H.fit_population_scale(df_full[trm], mu_pop, phi_pop)
    geo = H.add_geometry(df_full, mu_pop, phi_pop, sig_pop, CUT, DIRECTION)
    return geo.loc[df_full.index, H.GEOMETRY_COLS], geo["harp_p_cross"].values


def metrics(y, p):
    r, lift = ct.top_decile_lift(y, p)
    return {"auc": roc_auc_score(y, p), "avg_precision": average_precision_score(y, p),
            "top10_recall": r, "top10_lift": lift,
            "brier": brier_score_loss(y, np.clip(p, 0, 1))}


# ===========================================================================
def main():
    setup_logging(logfile="ablation.log")
    set_seed(SEED)
    set_plot_style()
    cfg = Config()

    df, fc = fe.build_features(dl.make_targets(dl.build_dataset(cfg), cfg), cfg,
                               save=False)
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    groups = {"self_report": select_features(fc, "self_report"),
              "wearable": select_features(fc, "wearable"),
              "multimodal": select_features(fc, "multimodal")}

    tasks = ct.define_tasks(df)
    d_task, y, desc = tasks["spike"]
    task_pos = df.index.get_indexer(d_task.index)
    pos_of = {p: k for k, p in enumerate(task_pos)}
    users_all = df["user_id"].values
    uu = np.unique(users_all)
    g_task = users_all[task_pos]
    log.info("spike task: n=%d, positives=%d (%.1f%%)", len(y), int(y.sum()),
             100 * y.mean())

    # ---------------- PART A : level-0 sweep ------------------------------
    log.info("=" * 72)
    log.info("PART A - level-0 sweep (all models x all feature groups)")
    log.info("=" * 72)
    oof = {}
    geo_cache = {}
    for te_u in uu:
        G, pcross = geometry_scores(df, task_pos, users_all, te_u)
        geo_cache[te_u] = (G, pcross)

    oof["Geometry (0 params)"] = np.full(len(y), np.nan)
    for te_u in uu:
        te_rows = [p for p in task_pos if users_all[p] == te_u]
        if not te_rows:
            continue
        oof["Geometry (0 params)"][[pos_of[p] for p in te_rows]] = \
            geo_cache[te_u][1][te_rows]

    for gname, feats in groups.items():
        for mname, mdl in level0_models(SEED).items():
            key = "%s | %s" % (mname, gname)
            s = np.full(len(y), np.nan)
            for te_u in uu:
                te_rows = [p for p in task_pos if users_all[p] == te_u]
                tr_rows = [p for p in task_pos if users_all[p] != te_u]
                if not te_rows:
                    continue
                ti = [pos_of[p] for p in te_rows]
                si = [pos_of[p] for p in tr_rows]
                X = df[feats].values
                s[ti] = fit_predict(mdl, X[tr_rows], y[si], X[te_rows])
            oof[key] = np.nan_to_num(s, nan=float(y.mean()))
            log.info("  %-34s AUC=%.4f AP=%.4f", key,
                     roc_auc_score(y, oof[key]), average_precision_score(y, oof[key]))

    # Geometry-augmented feature set (multimodal + geometry columns)
    key = "LightGBM | multimodal+geometry"
    s = np.full(len(y), np.nan)
    for te_u in uu:
        te_rows = [p for p in task_pos if users_all[p] == te_u]
        tr_rows = [p for p in task_pos if users_all[p] != te_u]
        if not te_rows:
            continue
        ti = [pos_of[p] for p in te_rows]; si = [pos_of[p] for p in tr_rows]
        G, _ = geo_cache[te_u]
        X = pd.concat([df[groups["multimodal"]].reset_index(drop=True),
                       G.reset_index(drop=True)], axis=1).values
        s[ti] = fit_predict(level0_models(SEED)["LightGBM"], X[tr_rows], y[si], X[te_rows])
    oof[key] = np.nan_to_num(s, nan=float(y.mean()))
    log.info("  %-34s AUC=%.4f AP=%.4f", key, roc_auc_score(y, oof[key]),
             average_precision_score(y, oof[key]))

    base = pd.DataFrame([{"model": k, **metrics(y, v)} for k, v in oof.items()])
    base = base.sort_values("auc", ascending=False).round(4)
    save_table(base, "table25_level0_breakdown")

    # ---------------- PART B : breakdown ----------------------------------
    log.info("=" * 72)
    log.info("PART B - complementarity and error structure")
    log.info("=" * 72)
    names = list(oof)
    R = pd.DataFrame(np.corrcoef(np.vstack([pd.Series(oof[n]).rank() for n in names])),
                     index=names, columns=names).round(3)
    save_table(R.reset_index().rename(columns={"index": "model"}),
               "table26_prediction_correlation")

    # Oracle bound: best achievable by picking, per sample, the model that ranks
    # that sample best. This upper-bounds any combiner and says whether the models
    # are complementary enough for stacking to be worth doing at all.
    top = base.head(6)["model"].tolist()
    M = np.vstack([pd.Series(oof[n]).rank(pct=True).values for n in top])
    oracle = np.where(y == 1, M.max(axis=0), M.min(axis=0))
    orc = metrics(y, oracle)
    log.info("oracle over top-6 models: AUC=%.4f AP=%.4f (upper bound on any combiner)",
             orc["auc"], orc["avg_precision"])

    # Leave-one-family-out on the strongest single configuration
    best_row = base.iloc[0]
    fams = {"HRV": "hrv_", "Sleep": "slp_", "Activity": "act_", "Steps": "stp_",
            "SpO2": "oxy_", "FitbitStress": "fbs_", "CrossModal": "x_",
            "Calendar": "cal_", "SelfReport": "sr_"}
    abl = []
    full = groups["multimodal"]
    ref = None
    for label, pre in [("none (full multimodal)", None)] + list(fams.items()):
        feats = full if pre is None else [f for f in full if not f.startswith(pre)]
        if len(feats) < 3:
            continue
        s = np.full(len(y), np.nan)
        for te_u in uu:
            te_rows = [p for p in task_pos if users_all[p] == te_u]
            tr_rows = [p for p in task_pos if users_all[p] != te_u]
            if not te_rows:
                continue
            ti = [pos_of[p] for p in te_rows]; si = [pos_of[p] for p in tr_rows]
            X = df[feats].values
            s[ti] = fit_predict(level0_models(SEED)["LogisticRegression"],
                                X[tr_rows], y[si], X[te_rows])
        s = np.nan_to_num(s, nan=float(y.mean()))
        m = metrics(y, s)
        if ref is None:
            ref = m
        abl.append({"removed": label, "n_features": len(feats),
                    "auc": round(m["auc"], 4), "avg_precision": round(m["avg_precision"], 4),
                    "auc_delta": round(m["auc"] - ref["auc"], 4),
                    "ap_delta": round(m["avg_precision"] - ref["avg_precision"], 4)})
        log.info("  without %-16s AUC=%.4f (%+.4f)", label, m["auc"],
                 m["auc"] - ref["auc"])
    save_table(pd.DataFrame(abl), "table27_feature_family_ablation_spike")

    # ---------------- PART C : stacking -----------------------------------
    log.info("=" * 72)
    log.info("PART C - nested stacked ensemble")
    log.info("=" * 72)
    stack_members = ["LogisticRegression", "RandomForest", "LightGBM", "XGBoost"]
    feats_for = groups["self_report"]

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    stack_oof = np.full(len(y), np.nan)
    stack_geo_oof = np.full(len(y), np.nan)
    simple_avg = np.full(len(y), np.nan)

    for te_u in uu:
        te_rows = [p for p in task_pos if users_all[p] == te_u]
        tr_rows = [p for p in task_pos if users_all[p] != te_u]
        if not te_rows:
            continue
        ti = [pos_of[p] for p in te_rows]; si = [pos_of[p] for p in tr_rows]
        Xf = df[feats_for].values
        ytr, yte_n = y[si], len(te_rows)
        g_tr = users_all[tr_rows]

        # inner grouped CV on TRAINING participants -> honest meta-features
        n_splits = min(5, len(np.unique(g_tr)))
        inner = GroupKFold(n_splits=n_splits)
        Ztr = np.zeros((len(tr_rows), len(stack_members)))
        for itr, ite in inner.split(Xf[tr_rows], ytr, g_tr):
            for j, mn in enumerate(stack_members):
                Ztr[ite, j] = fit_predict(level0_models(SEED, True)[mn],
                                          Xf[tr_rows][itr], ytr[itr],
                                          Xf[tr_rows][ite])
        # level-0 refit on all training rows -> test meta-features
        Zte = np.zeros((yte_n, len(stack_members)))
        for j, mn in enumerate(stack_members):
            Zte[:, j] = fit_predict(level0_models(SEED, True)[mn],
                                    Xf[tr_rows], ytr, Xf[te_rows])

        meta = LogisticRegression(penalty="l2", C=1.0, max_iter=2000,
                                  random_state=SEED)
        if len(np.unique(ytr)) > 1:
            meta.fit(logit(Ztr), ytr)
            stack_oof[ti] = meta.predict_proba(logit(Zte))[:, 1]
        else:
            stack_oof[ti] = float(ytr.mean())
        simple_avg[ti] = Zte.mean(axis=1)

        # stack + geometry as an extra meta-feature
        _, pcross = geo_cache[te_u]
        g_tr_scores = pcross[tr_rows]
        g_te_scores = pcross[te_rows]
        Ztr2 = np.column_stack([Ztr, g_tr_scores])
        Zte2 = np.column_stack([Zte, g_te_scores])
        meta2 = LogisticRegression(penalty="l2", C=1.0, max_iter=2000,
                                   random_state=SEED)
        if len(np.unique(ytr)) > 1:
            meta2.fit(logit(Ztr2), ytr)
            stack_geo_oof[ti] = meta2.predict_proba(logit(Zte2))[:, 1]
        else:
            stack_geo_oof[ti] = float(ytr.mean())

    for nm, arr in (("Simple average (4 models)", simple_avg),
                    ("Stacked LR meta-learner", stack_oof),
                    ("Stacked + geometry", stack_geo_oof)):
        oof[nm] = np.nan_to_num(arr, nan=float(y.mean()))
        m = metrics(y, oof[nm])
        log.info("  %-28s AUC=%.4f AP=%.4f top10=%.3f", nm, m["auc"],
                 m["avg_precision"], m["top10_recall"])

    final = pd.DataFrame([{"model": k, **metrics(y, v)} for k, v in oof.items()])
    final = final.sort_values("auc", ascending=False).round(4)
    save_table(final, "table28_final_model_comparison")

    # ---------------- PART D : statistics ---------------------------------
    log.info("=" * 72)
    log.info("PART D - significance vs the strongest single baseline")
    log.info("=" * 72)
    single = [k for k in oof if "|" in k]
    best_single = max(single, key=lambda k: roc_auc_score(y, oof[k]))
    log.info("strongest single baseline: %s (AUC %.4f)", best_single,
             roc_auc_score(y, oof[best_single]))

    rng = np.random.default_rng(SEED)
    rows = []
    for k in oof:
        if k == best_single:
            continue
        t = ct.delong_test(y, oof[k], oof[best_single])
        # bootstrap CI for the AP difference (DeLong covers AUC only)
        diffs = []
        for _ in range(600):
            idx = rng.integers(0, len(y), len(y))
            if y[idx].sum() < 2:
                continue
            diffs.append(average_precision_score(y[idx], oof[k][idx])
                         - average_precision_score(y[idx], oof[best_single][idx]))
        lo, hi = np.percentile(diffs, [2.5, 97.5]) if diffs else (np.nan, np.nan)
        rows.append({"model": k, "auc": round(t["auc_1"], 4),
                     "auc_vs_best_single": round(t["diff"], 4),
                     "delong_p": round(t["p_value"], 5),
                     "ap": round(average_precision_score(y, oof[k]), 4),
                     "ap_diff": round(np.mean(diffs), 4) if diffs else np.nan,
                     "ap_ci_low": round(lo, 4), "ap_ci_high": round(hi, 4),
                     "ap_ci_excludes_zero": bool(np.isfinite(lo) and (lo > 0 or hi < 0))})
    stat = pd.DataFrame(rows).sort_values("auc", ascending=False).round(5)
    save_table(stat, "table29_stacking_significance")

    np.savez_compressed(MODEL_DIR / "ablation_oof.npz", y=y, **oof)

    print("\n" + "=" * 96)
    print("LEVEL-0 BREAKDOWN (spike task, LOSO, no SMOTE)")
    print("=" * 96)
    print(base.to_string(index=False))
    print("\nOracle over top-6 (upper bound on ANY combiner): AUC=%.4f  AP=%.4f"
          % (orc["auc"], orc["avg_precision"]))
    print("\n" + "=" * 96)
    print("FINAL COMPARISON INCLUDING ENSEMBLES")
    print("=" * 96)
    print(final.to_string(index=False))
    print("\n" + "=" * 96)
    print("SIGNIFICANCE vs strongest single baseline: %s" % best_single)
    print("=" * 96)
    print(stat.to_string(index=False))
    print("\nABLATION_DONE")


if __name__ == "__main__":
    main()
