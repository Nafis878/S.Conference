"""
Model definitions, cross-validation, metrics and statistical significance tests.

EVALUATION DESIGN
-----------------
Primary   Leave-One-Subject-Out (LOSO).  Every participant is held out in turn,
          so no participant contributes to both training and testing.  This is
          the honest estimate of how the model generalises to a *new student*.
Secondary Stratified 80/20 split over participant-days, reported for comparison
          with the (optimistic) within-population setting used by much of the
          literature.

Because several participants never report a High-stress day (and one never
reports a Low day), per-fold multi-class metrics are undefined for many LOSO
folds.  Headline metrics are therefore computed on the POOLED out-of-fold
predictions - every participant-day is predicted exactly once by a model that
never saw that participant - which keeps AUC, MCC and Kappa well defined.
Per-fold accuracy is retained separately as the paired sample for the Friedman
and Wilcoxon tests.

LEAKAGE CONTROL
---------------
Scaling and SMOTE live INSIDE the cross-validation pipeline, so they are fitted
on training folds only.  SMOTE is never applied to a test fold.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, log_loss, matthews_corrcoef,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from utils import CLASS_NAMES, MODEL_ORDER, RANDOM_SEED, select_features

log = logging.getLogger("ssaqs.models")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------
def get_classifiers(seed=RANDOM_SEED, fast=False):
    """The six classifiers evaluated in every experiment."""
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    models = {
        "LogisticRegression": LogisticRegression(
            penalty="l2", C=1.0, max_iter=3000, random_state=seed,
            class_weight=None, n_jobs=1),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=seed, n_jobs=1, min_samples_leaf=2),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9,
            colsample_bytree=0.9, reg_lambda=1.0, random_state=seed,
            tree_method="hist", eval_metric="mlogloss", n_jobs=1, verbosity=0),
        "SVM-RBF": SVC(
            kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=seed),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.08, num_leaves=31, subsample=0.9,
            colsample_bytree=0.9, random_state=seed, n_jobs=1, verbose=-1),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64), max_iter=600, early_stopping=True,
            n_iter_no_change=20, random_state=seed),
    }
    if fast:
        for slow in ("SVM-RBF", "MLP"):
            models.pop(slow, None)
    return models


def get_regressors(seed=RANDOM_SEED, fast=False):
    """Regression counterparts, used when --task regression."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    models = {
        "Ridge": Ridge(alpha=1.0, random_state=seed),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, random_state=seed, n_jobs=1, min_samples_leaf=2),
        "XGBoost": XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9,
            colsample_bytree=0.9, random_state=seed, tree_method="hist", n_jobs=1),
        "SVR-RBF": SVR(kernel="rbf", C=1.0, gamma="scale"),
        "LightGBM": LGBMRegressor(
            n_estimators=300, learning_rate=0.08, num_leaves=31,
            random_state=seed, n_jobs=1, verbose=-1),
        "MLP": MLPRegressor(
            hidden_layer_sizes=(128, 64), max_iter=600, early_stopping=True,
            random_state=seed),
    }
    if fast:
        for slow in ("SVR-RBF", "MLP"):
            models.pop(slow, None)
    return models


def build_pipeline(model, use_smote, seed=RANDOM_SEED):
    """Wrap a model in scaling (+ optional SMOTE), fitted per training fold only."""
    steps = [("scaler", StandardScaler())]
    if use_smote:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        steps.append(("smote", SMOTE(random_state=seed, k_neighbors=5)))
        steps.append(("model", clone(model)))
        return ImbPipeline(steps)
    from sklearn.pipeline import Pipeline
    steps.append(("model", clone(model)))
    return Pipeline(steps)


def _fit_predict(pipe, Xtr, ytr, Xte, classes, use_smote, seed):
    """Fit one fold and return (hard predictions, probability matrix).

    SMOTE is downgraded or skipped when a training fold has a class too small
    for the requested neighbourhood, which happens for rare High-stress folds.
    """
    if use_smote:
        counts = pd.Series(ytr).value_counts()
        k = int(min(5, counts.min() - 1))
        if counts.min() < 2 or k < 1 or len(counts) < 2:
            pipe = build_pipeline(pipe.named_steps["model"], False, seed)
        else:
            pipe.set_params(smote__k_neighbors=k)
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    proba = np.full((len(Xte), len(classes)), np.nan)
    if hasattr(pipe, "predict_proba"):
        p = pipe.predict_proba(Xte)
        seen = list(pipe.named_steps["model"].classes_ if
                    hasattr(pipe.named_steps["model"], "classes_") else classes)
        for j, c in enumerate(seen):
            if c in classes:
                proba[:, list(classes).index(c)] = p[:, j]
        proba = np.nan_to_num(proba)
        s = proba.sum(axis=1, keepdims=True)
        proba = np.divide(proba, s, out=np.full_like(proba, 1.0 / len(classes)), where=s > 0)
    return pred, proba


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_metrics(y_true, y_pred, proba=None, classes=CLASS_NAMES):
    """Full metric battery for a pooled set of multi-class predictions."""
    classes = list(classes)
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted",
                                              zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted",
                                        zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "balanced_accuracy": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
    # scikit-learn requires `labels` to be sorted, so the probability columns are
    # reordered from the semantic Low/Medium/High order into sorted order.
    present = sorted([c for c in classes if c in set(y_true)])
    if proba is not None and len(present) > 1:
        try:
            idx = [classes.index(c) for c in present]
            p = proba[:, idx]
            p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
            m["auc_roc_ovr_weighted"] = roc_auc_score(
                y_true, p, multi_class="ovr", average="weighted", labels=present)
            m["log_loss"] = log_loss(y_true, p, labels=present)
        except Exception as exc:
            log.debug("AUC/logloss unavailable: %s", exc)
            m["auc_roc_ovr_weighted"] = np.nan
            m["log_loss"] = np.nan
    else:
        m["auc_roc_ovr_weighted"] = np.nan
        m["log_loss"] = np.nan

    # Per-class precision / recall / F1
    for i, c in enumerate(classes):
        m["precision_%s" % c] = precision_score(y_true, y_pred, labels=[c],
                                                average="micro", zero_division=0)
        m["recall_%s" % c] = recall_score(y_true, y_pred, labels=[c],
                                          average="micro", zero_division=0)
        m["f1_%s" % c] = f1_score(y_true, y_pred, labels=[c], average="micro",
                                  zero_division=0)
    return m


def regression_metrics(y_true, y_pred):
    """Metrics for the regression variant of the task."""
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "pearson_r": float(pd.Series(y_true).corr(pd.Series(y_pred))),
    }


# ---------------------------------------------------------------------------
# Cross-validation drivers
# ---------------------------------------------------------------------------
def run_loso(df, feature_cols, model, model_name, use_smote, cfg,
             target_col="target", classes=CLASS_NAMES):
    """Leave-One-Subject-Out CV. Returns pooled predictions and per-fold accuracy."""
    X = df[feature_cols].values
    y = df[target_col].values
    groups = df["user_id"].values
    logo = LeaveOneGroupOut()
    splits = list(logo.split(X, y, groups))
    is_clf = cfg.task == "classification"
    # XGBoost requires contiguous integer labels, so classification runs on
    # class codes internally and maps back to names for reporting.
    codes = list(range(len(classes)))
    y_fit = np.array([list(classes).index(v) for v in y]) if is_clf else y

    def one_fold(tr, te):
        pipe = build_pipeline(model, use_smote and is_clf, cfg.seed)
        if is_clf:
            pred, proba = _fit_predict(pipe, X[tr], y_fit[tr], X[te], codes,
                                       use_smote, cfg.seed)
            acc = accuracy_score(y_fit[te], pred)
            return te, pred, proba, acc, int(groups[te][0])
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        return te, pred, None, r2_score(y[te], pred) if len(te) > 1 else np.nan, \
            int(groups[te][0])

    results = Parallel(n_jobs=cfg.n_jobs, backend="loky", verbose=0)(
        delayed(one_fold)(tr, te) for tr, te in splits)

    oof_pred = np.empty(len(df), dtype=object if is_clf else float)
    oof_proba = np.zeros((len(df), len(classes))) if is_clf else None
    fold_scores, fold_users = [], []
    for te, pred, proba, score, uid in results:
        oof_pred[te] = pred
        if is_clf and proba is not None:
            oof_proba[te] = proba
        fold_scores.append(score)
        fold_users.append(uid)

    if is_clf:   # map integer codes back to class names
        oof_pred = np.array([classes[int(c)] for c in oof_pred], dtype=object)

    return {
        "model": model_name,
        "y_true": y,
        "y_pred": oof_pred,
        "proba": oof_proba,
        "fold_scores": np.array(fold_scores, dtype=float),
        "fold_users": fold_users,
        "user_id": groups,
    }


def run_holdout(df, feature_cols, model, model_name, use_smote, cfg,
                target_col="target", classes=CLASS_NAMES):
    """Stratified 80/20 split over participant-days (secondary evaluation)."""
    X = df[feature_cols].values
    y = df[target_col].values
    is_clf = cfg.task == "classification"
    strat = y if is_clf else None
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=cfg.holdout_test_size, random_state=cfg.seed, stratify=strat)
    pipe = build_pipeline(model, use_smote and is_clf, cfg.seed)
    if is_clf:
        codes = list(range(len(classes)))
        ytr_c = np.array([list(classes).index(v) for v in ytr])
        pred_c, proba = _fit_predict(pipe, Xtr, ytr_c, Xte, codes, use_smote, cfg.seed)
        pred = np.array([classes[int(c)] for c in pred_c], dtype=object)
        m = classification_metrics(yte, pred, proba, classes)
    else:
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        m = regression_metrics(yte, pred)
    m.update({"model": model_name, "evaluation": "holdout_80_20"})
    return m


def run_experiment(df, feature_cols, cfg, experiment, use_smote,
                   target_col="target", classes=CLASS_NAMES, with_holdout=True):
    """Run every model for one experiment (feature group) under one SMOTE setting."""
    feats = select_features(feature_cols, experiment)
    models = (get_classifiers(cfg.seed, cfg.fast) if cfg.task == "classification"
              else get_regressors(cfg.seed, cfg.fast))
    rows, raw = [], {}
    log.info("--- %s | %d features | SMOTE=%s | %s ---",
             experiment, len(feats), use_smote, target_col)
    for name, mdl in models.items():
        res = run_loso(df, feats, mdl, name, use_smote, cfg, target_col, classes)
        if cfg.task == "classification":
            m = classification_metrics(res["y_true"], res["y_pred"], res["proba"], classes)
        else:
            m = regression_metrics(res["y_true"], res["y_pred"].astype(float))
        m.update({
            "model": name, "experiment": experiment, "smote": use_smote,
            "evaluation": "LOSO", "n_features": len(feats),
            "target_scheme": target_col,
            "loso_fold_mean": float(np.nanmean(res["fold_scores"])),
            "loso_fold_std": float(np.nanstd(res["fold_scores"])),
        })
        rows.append(m)
        raw[name] = res
        key = "accuracy" if cfg.task == "classification" else "r2"
        log.info("  %-18s %s=%.3f  f1=%.3f  auc=%.3f",
                 name, key, m.get(key, np.nan), m.get("f1_weighted", np.nan),
                 m.get("auc_roc_ovr_weighted", np.nan))
        if with_holdout:
            h = run_holdout(df, feats, mdl, name, use_smote, cfg, target_col, classes)
            h.update({"experiment": experiment, "smote": use_smote,
                      "n_features": len(feats), "target_scheme": target_col})
            rows.append(h)
    return pd.DataFrame(rows), raw


# ---------------------------------------------------------------------------
# Statistical significance
# ---------------------------------------------------------------------------
def friedman_nemenyi(fold_matrix):
    """Friedman omnibus test across models, with Nemenyi post-hoc if significant.

    ``fold_matrix`` is a (n_folds x n_models) DataFrame of per-participant scores.
    """
    from scipy.stats import friedmanchisquare
    mat = fold_matrix.dropna(axis=0, how="any")
    out = {"n_folds": len(mat), "models": list(mat.columns)}
    if len(mat) < 3 or mat.shape[1] < 3:
        out.update({"statistic": np.nan, "p_value": np.nan, "significant": False,
                    "nemenyi": None})
        return out
    stat, p = friedmanchisquare(*[mat[c].values for c in mat.columns])
    out.update({"statistic": float(stat), "p_value": float(p),
                "significant": bool(p < 0.05)})
    out["mean_rank"] = mat.rank(axis=1, ascending=False).mean().to_dict()
    if p < 0.05:
        try:
            import scikit_posthocs as sp
            out["nemenyi"] = sp.posthoc_nemenyi_friedman(mat.values)
            out["nemenyi"].columns = mat.columns
            out["nemenyi"].index = mat.columns
        except Exception as exc:
            log.warning("Nemenyi post-hoc unavailable: %s", exc)
            out["nemenyi"] = None
    else:
        out["nemenyi"] = None
    return out


def critical_difference(n_models, n_folds, alpha=0.05):
    """Nemenyi critical difference for a CD diagram."""
    # Studentised range statistic / sqrt(2) at alpha=0.05, for k = 2..10 models.
    q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
           7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
    q = q05.get(n_models, 3.164)
    return q * np.sqrt(n_models * (n_models + 1) / (6.0 * n_folds))


def paired_test(a, b, name_a="A", name_b="B"):
    """Wilcoxon signed-rank plus paired t-test between two per-fold score vectors."""
    from scipy.stats import ttest_rel, wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    out = {"comparison": "%s vs %s" % (name_a, name_b), "n": int(len(a)),
           "mean_a": float(np.mean(a)) if len(a) else np.nan,
           "mean_b": float(np.mean(b)) if len(b) else np.nan}
    out["mean_diff"] = out["mean_b"] - out["mean_a"]
    if len(a) < 5 or np.allclose(a, b):
        out.update({"wilcoxon_p": np.nan, "ttest_p": np.nan, "significant": False})
        return out
    try:
        _, wp = wilcoxon(a, b)
    except ValueError:
        wp = np.nan
    _, tp = ttest_rel(a, b)
    # Cohen's d for paired samples
    d = (b - a)
    out.update({"wilcoxon_p": float(wp), "ttest_p": float(tp),
                "cohens_d": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan,
                "significant": bool((wp if np.isfinite(wp) else tp) < 0.05)})
    return out


def confusion_for(res, classes=CLASS_NAMES, normalize="true"):
    """Normalised confusion matrix from pooled out-of-fold predictions."""
    return confusion_matrix(res["y_true"], res["y_pred"], labels=list(classes),
                            normalize=normalize)
