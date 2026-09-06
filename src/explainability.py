"""
SHAP explainability for the best multimodal model.

The best Experiment-3 model is refitted on a stratified 80% training split and
explained on the held-out 20%, so the attributions describe behaviour on data
the explainer's model never saw.  TreeSHAP is used for the tree ensembles
(exact and fast); permutation SHAP is the fallback for the linear / SVM / MLP
models.

The headline analysis is the MODALITY CONTRIBUTION: mean |SHAP| summed within
the self-report, wearable and cross-modal feature groups, which quantifies how
much of the model's predictive signal each sensing channel actually supplies.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import CLASS_NAMES, modality_of, select_features

log = logging.getLogger("ssaqs.shap")

TREE_MODELS = {"RandomForest", "XGBoost", "LightGBM"}


def _as_class_list(shap_values, n_classes, n_features):
    """Normalise SHAP output to a list of (n_samples, n_features) arrays per class.

    shap returns either a list (older API) or a 3-D array whose class axis may
    be first or last depending on the model family and version.
    """
    if isinstance(shap_values, list):
        return [np.asarray(s) for s in shap_values]
    arr = np.asarray(shap_values)
    if arr.ndim == 2:
        return [arr]
    if arr.ndim == 3:
        if arr.shape[-1] == n_classes and arr.shape[1] == n_features:
            return [arr[:, :, k] for k in range(arr.shape[-1])]       # (n, f, c)
        if arr.shape[0] == n_classes and arr.shape[-1] == n_features:
            return [arr[k] for k in range(arr.shape[0])]              # (c, n, f)
    raise ValueError("Unexpected SHAP shape: %s" % (arr.shape,))


def compute_shap(df, feature_cols, best_model_name, cfg, experiment="multimodal",
                 classes=CLASS_NAMES, max_display_samples=600):
    """Fit the best model on a train split and compute SHAP values on the test split.

    Returns a dict with the per-class SHAP matrices, the explained feature frame
    and the fitted model, ready for plotting and tabulation.
    """
    import shap
    from models import get_classifiers

    feats = select_features(feature_cols, experiment)
    X = df[feats].copy()
    y = np.array([list(classes).index(v) for v in df["target"].values])

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=cfg.holdout_test_size, random_state=cfg.seed, stratify=y)

    # Scale exactly as the CV pipeline does, fitted on training data only.
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = pd.DataFrame(scaler.transform(Xtr), columns=feats, index=Xtr.index)
    Xte_s = pd.DataFrame(scaler.transform(Xte), columns=feats, index=Xte.index)

    model = get_classifiers(cfg.seed).get(best_model_name)
    if model is None:
        raise ValueError("Unknown model for SHAP: %s" % best_model_name)

    fit_tr, fit_y = Xtr_s, ytr
    if cfg.use_smote:
        from imblearn.over_sampling import SMOTE
        k = int(min(5, pd.Series(ytr).value_counts().min() - 1))
        if k >= 1:
            fit_tr, fit_y = SMOTE(random_state=cfg.seed, k_neighbors=k).fit_resample(Xtr_s, ytr)
    model.fit(fit_tr, fit_y)
    log.info("SHAP: fitted %s on %d training rows (%d features), explaining %d test rows",
             best_model_name, len(fit_tr), len(feats), len(Xte_s))

    if len(Xte_s) > max_display_samples:
        Xte_s = Xte_s.sample(max_display_samples, random_state=cfg.seed)
        yte = yte[[Xte.index.get_loc(i) for i in Xte_s.index]]

    if best_model_name in TREE_MODELS:
        explainer = shap.TreeExplainer(model)
        raw = explainer.shap_values(Xte_s, check_additivity=False)
    else:
        bg = shap.sample(fit_tr, min(100, len(fit_tr)), random_state=cfg.seed)
        explainer = shap.Explainer(model.predict_proba, bg)
        raw = explainer(Xte_s.iloc[:min(200, len(Xte_s))]).values
        Xte_s = Xte_s.iloc[:min(200, len(Xte_s))]
        yte = yte[:len(Xte_s)]

    per_class = _as_class_list(raw, len(classes), len(feats))
    if len(per_class) == 1 and len(classes) > 1:      # binary-style output
        per_class = [-per_class[0], per_class[0], per_class[0]][:len(classes)]

    log.info("SHAP values computed: %d classes x %s", len(per_class), per_class[0].shape)
    return {
        "shap_per_class": per_class,
        "X": Xte_s,
        "y": yte,
        "features": feats,
        "classes": list(classes),
        "model": model,
        "model_name": best_model_name,
        "explainer": explainer,
    }


def global_importance(shap_res, top_n=None):
    """Mean |SHAP| per feature, averaged over classes, with modality labels."""
    feats = shap_res["features"]
    stacked = np.mean([np.abs(s).mean(axis=0) for s in shap_res["shap_per_class"]], axis=0)
    out = pd.DataFrame({
        "feature": feats,
        "mean_abs_shap": stacked,
        "modality": [modality_of(f) for f in feats],
    })
    # Direction: sign of the correlation between the feature and its SHAP value
    # for the High-stress class - i.e. does more of this feature push toward High?
    hi = shap_res["classes"].index("High") if "High" in shap_res["classes"] else -1
    sv = shap_res["shap_per_class"][hi]
    X = shap_res["X"].values
    dirs = []
    for j in range(len(feats)):
        if np.std(X[:, j]) < 1e-12 or np.std(sv[:, j]) < 1e-12:
            dirs.append("n/a")
        else:
            r = np.corrcoef(X[:, j], sv[:, j])[0, 1]
            dirs.append("+ (higher -> High stress)" if r > 0 else "- (higher -> lower stress)")
    out["direction_high_class"] = dirs
    out = out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out.head(top_n) if top_n else out


def modality_contribution(shap_res):
    """Share of total mean |SHAP| attributable to each modality group."""
    imp = global_importance(shap_res)
    g = imp.groupby("modality")["mean_abs_shap"].agg(["sum", "mean", "count"])
    g["pct_of_total"] = 100.0 * g["sum"] / g["sum"].sum()
    g = g.rename(columns={"sum": "total_mean_abs_shap",
                          "mean": "avg_mean_abs_shap",
                          "count": "n_features"})
    g = g.reset_index().sort_values("pct_of_total", ascending=False)
    log.info("modality contribution: %s",
             {r["modality"]: round(r["pct_of_total"], 1) for _, r in g.iterrows()})
    return g


def per_class_importance(shap_res, top_n=10):
    """Top features for each stress class separately."""
    rows = []
    for k, cname in enumerate(shap_res["classes"]):
        m = np.abs(shap_res["shap_per_class"][k]).mean(axis=0)
        order = np.argsort(m)[::-1][:top_n]
        for rank, j in enumerate(order, 1):
            f = shap_res["features"][j]
            rows.append({"stress_class": cname, "rank": rank, "feature": f,
                         "modality": modality_of(f), "mean_abs_shap": m[j]})
    return pd.DataFrame(rows)


def top_interaction_pair(shap_res):
    """The two highest-importance features, used for the interaction plot."""
    imp = global_importance(shap_res, top_n=2)
    return imp["feature"].tolist()
