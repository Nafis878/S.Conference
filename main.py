"""
Bridging Self-Report and Physiological Signals for Student Stress Prediction
===========================================================================
End-to-end research pipeline over the SSAQS dataset.

    python main.py --task classification --experiment all

Produces every figure in outputs/figures/, every table in outputs/tables/ and
the fitted best model in outputs/models/.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import data_loader as dl                     # noqa: E402
import feature_engineering as fe             # noqa: E402
import models as M                           # noqa: E402
import visualization as viz                  # noqa: E402
from utils import (CLASS_NAMES, Config, EXPERIMENT_ORDER, EXPERIMENTS, MODEL_DIR,
                   TAB_DIR, ensure_dirs, modality_of, save_table, select_features,
                   set_plot_style, set_seed, setup_logging)  # noqa: E402

log = logging.getLogger("ssaqs.main")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def table1_dataset_characteristics(raw_df, model_df, feature_cols, cfg):
    """Table 1: cohort, coverage and class-distribution summary."""
    fams = {"hrv_rmssd_mean": "HRV", "slp_overall_score": "Sleep", "stp_total": "Steps",
            "act_wear_minutes": "Activity", "oxy_spo2_mean": "SpO2",
            "fbs_stress_score": "Fitbit stress score"}
    rows = [
        ("Participants (total)", raw_df["user_id"].nunique()),
        ("Participants with Fitbit data", int(raw_df.loc[raw_df["has_fitbit"], "user_id"].nunique())),
        ("Participants in modelling cohort", model_df["user_id"].nunique()),
        ("Universities", int(raw_df["university"].nunique()) if "university" in raw_df else "n/a"),
        ("Courses", int(raw_df["course"].nunique()) if "course" in raw_df else "n/a"),
        ("Participant-days with questionnaire", len(raw_df)),
        ("Participant-days in modelling cohort", int(len(model_df))),
        ("Collection period", "%s to %s" % (pd.to_datetime(raw_df["date"]).min().date(),
                                            pd.to_datetime(raw_df["date"]).max().date())),
        ("Median days per participant", float(raw_df.groupby("user_id").size().median())),
        ("Mean self-reported stress (0-100)", round(float(raw_df["self_stress"].mean()), 2)),
        ("SD self-reported stress", round(float(raw_df["self_stress"].std()), 2)),
        ("Mean self-reported anxiety (0-100)", round(float(raw_df["self_anxiety"].mean()), 2)),
        ("Between-participant SD of mean stress",
         round(float(raw_df.groupby("user_id")["self_stress"].mean().std()), 2)),
    ]
    for e in EXPERIMENT_ORDER:
        rows.append(("Features - %s" % EXPERIMENTS[e].split(":")[1].strip(),
                     len(select_features(feature_cols, e))))
    # Coverage must be read off the PRE-imputation frame; model_df has already
    # had its sensor gaps filled, so notna() there would report ~100% for all.
    fitbit_days = raw_df[raw_df["has_fitbit"]]
    for col, lab in fams.items():
        if col in fitbit_days.columns:
            rows.append(("Coverage - %s (%% of Fitbit-user days)" % lab,
                         round(100.0 * fitbit_days[col].notna().mean(), 1)))
    for scheme in ("absolute", "personalized"):
        c = "target_cls_%s" % scheme
        if c in model_df.columns:
            vc = model_df[c].value_counts()
            for cls in CLASS_NAMES:
                rows.append(("Class %s (%s scheme)" % (cls, scheme),
                             "%d (%.1f%%)" % (vc.get(cls, 0), 100.0 * vc.get(cls, 0) / len(model_df))))
    t = pd.DataFrame(rows, columns=["characteristic", "value"])
    save_table(t, "table1_dataset_characteristics")
    return t


def table3_results(results):
    """Table 3: every model x experiment with the full metric battery."""
    cols = ["experiment", "model", "evaluation", "smote", "n_features", "accuracy",
            "precision_weighted", "recall_weighted", "f1_weighted", "f1_macro",
            "auc_roc_ovr_weighted", "mcc", "kappa", "log_loss", "balanced_accuracy",
            "loso_fold_mean", "loso_fold_std"]
    d = results[[c for c in cols if c in results.columns]].copy()
    num = d.select_dtypes("number").columns
    d[num] = d[num].round(4)
    d["experiment"] = pd.Categorical(d["experiment"], EXPERIMENT_ORDER, ordered=True)
    d = d.sort_values(["evaluation", "experiment", "smote", "f1_weighted"],
                      ascending=[True, True, True, False])
    save_table(d, "table3_classification_results")
    return d


def table4_best_models(results, stats, per_class_rows):
    """Table 4: best model per experiment with significance versus Experiment 1."""
    d = results[(results["evaluation"] == "LOSO") & (results["smote"])]
    if d.empty:
        d = results[results["evaluation"] == "LOSO"]
    best = d.loc[d.groupby("experiment")["f1_weighted"].idxmax()].copy()
    best["experiment"] = pd.Categorical(best["experiment"], EXPERIMENT_ORDER, ordered=True)
    best = best.sort_values("experiment")
    keep = ["experiment", "model", "n_features", "accuracy", "f1_weighted",
            "auc_roc_ovr_weighted", "mcc", "kappa", "balanced_accuracy",
            "loso_fold_mean", "loso_fold_std"]
    out = best[[c for c in keep if c in best.columns]].copy()
    sig = {s["comparison"]: s for s in stats.get("pairwise", [])}
    notes, pvals = [], []
    for _, r in out.iterrows():
        key = [k for k in sig if k.endswith(r["experiment"])]
        if key:
            s = sig[key[0]]
            pvals.append(round(s["wilcoxon_p"], 4) if np.isfinite(s["wilcoxon_p"]) else np.nan)
            notes.append("%s (d=%.2f)" % ("significant" if s["significant"] else "n.s.",
                                          s.get("cohens_d", np.nan)))
        else:
            pvals.append(np.nan)
            notes.append("reference")
    out["wilcoxon_p_vs_exp1"] = pvals
    out["significance"] = notes
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(4)
    save_table(out, "table4_best_model_comparison")
    if per_class_rows is not None and len(per_class_rows):
        save_table(per_class_rows, "table4b_per_class_metrics")
    return out


def table5_shap(importance, contrib, per_class):
    """Table 5: top-10 SHAP features plus the modality contribution breakdown."""
    top = importance.head(10)[["rank", "feature", "modality", "mean_abs_shap",
                               "direction_high_class"]].copy()
    top["mean_abs_shap"] = top["mean_abs_shap"].round(5)
    save_table(top, "table5_top_shap_features")
    save_table(contrib.round(4), "table5b_modality_contribution")
    save_table(per_class.round(5), "table5c_per_class_shap")
    return top


def table6_ablation(results, ablation_rows):
    """Table 6: SMOTE ablation plus leave-one-feature-group-out results."""
    d = results[results["evaluation"] == "LOSO"]
    piv = d.pivot_table(index=["experiment", "model"], columns="smote",
                        values=["f1_weighted", "accuracy", "mcc"])
    piv.columns = ["%s_%s" % (a, "smote" if b else "no_smote") for a, b in piv.columns]
    piv = piv.reset_index()
    if "f1_weighted_smote" in piv and "f1_weighted_no_smote" in piv:
        piv["f1_delta_smote"] = (piv["f1_weighted_smote"] - piv["f1_weighted_no_smote"]).round(4)
    num = piv.select_dtypes("number").columns
    piv[num] = piv[num].round(4)
    save_table(piv, "table6_smote_ablation")
    if ablation_rows is not None and len(ablation_rows):
        save_table(ablation_rows.round(4), "table6b_feature_group_ablation")
    return piv


# ---------------------------------------------------------------------------
# Experiment orchestration
# ---------------------------------------------------------------------------
def run_all_experiments(df, feature_cols, cfg, experiments, target_col="target"):
    """Run every requested experiment under both SMOTE settings."""
    all_res, raw_store = [], {}
    # The SMOTE ablation only makes sense when SMOTE is enabled at all; with
    # --no-smote the sweep collapses to the single un-resampled setting, and
    # raw_store must then be keyed off that run.
    if cfg.task != "classification" or not cfg.use_smote:
        smote_settings = [False]
    else:
        smote_settings = [True, False]
    for use_smote in smote_settings:
        for exp in experiments:
            res, raw = M.run_experiment(df, feature_cols, cfg, exp, use_smote,
                                        target_col=target_col,
                                        with_holdout=(use_smote == smote_settings[0]))
            all_res.append(res)
            if use_smote == smote_settings[0]:
                raw_store[exp] = raw
    return pd.concat(all_res, ignore_index=True), raw_store


def statistical_tests(raw_store, cfg):
    """Friedman + Nemenyi across models, and paired tests across experiments."""
    out = {}
    # (a) Model comparison within the multimodal experiment.
    ref_exp = "multimodal" if "multimodal" in raw_store else list(raw_store)[0]
    fold_df = pd.DataFrame({name: res["fold_scores"]
                            for name, res in raw_store[ref_exp].items()})
    out["friedman"] = M.friedman_nemenyi(fold_df)
    out["fold_matrix"] = fold_df
    out["reference_experiment"] = ref_exp
    log.info("Friedman across models (%s): chi2=%.3f p=%.4g significant=%s",
             ref_exp, out["friedman"]["statistic"], out["friedman"]["p_value"],
             out["friedman"]["significant"])

    # (b) Best Experiment-1 model versus every other experiment's best model.
    def best_of(exp):
        return max(raw_store[exp],
                   key=lambda m: np.nanmean(raw_store[exp][m]["fold_scores"]))

    pairwise = []
    if "self_report" in raw_store:
        base_m = best_of("self_report")
        base = raw_store["self_report"][base_m]["fold_scores"]
        for exp in raw_store:
            if exp == "self_report":
                continue
            m = best_of(exp)
            t = M.paired_test(base, raw_store[exp][m]["fold_scores"],
                              "self_report", exp)
            t.update({"model_a": base_m, "model_b": m})
            pairwise.append(t)
            log.info("paired test %s(%s) vs %s(%s): mean %.3f -> %.3f, "
                     "wilcoxon p=%.4g, significant=%s",
                     "self_report", base_m, exp, m, t["mean_a"], t["mean_b"],
                     t["wilcoxon_p"], t["significant"])
    out["pairwise"] = pairwise
    return out


def feature_group_ablation(df, feature_cols, cfg, best_model_name):
    """Leave-one-sensor-family-out ablation on the multimodal feature set."""
    feats = select_features(feature_cols, "multimodal")
    families = {"HRV": "hrv_", "Sleep": "slp_", "Activity": "act_", "Steps": "stp_",
                "SpO2": "oxy_", "Fitbit stress": "fbs_", "Cross-modal": "x_",
                "Calendar": "cal_", "Self-report": "sr_"}
    models = M.get_classifiers(cfg.seed)
    # Explicit None check: `x or y` would call bool() on the estimator, and
    # sklearn ensembles raise from __len__ before they are fitted.
    mdl = models.get(best_model_name)
    if mdl is None:
        mdl = list(models.values())[0]
    rows = []
    base = M.run_loso(df, feats, mdl, best_model_name, cfg.use_smote, cfg)
    base_m = M.classification_metrics(base["y_true"], base["y_pred"], base["proba"])
    rows.append({"removed": "none (full multimodal)", "n_features": len(feats),
                 "accuracy": base_m["accuracy"], "f1_weighted": base_m["f1_weighted"],
                 "mcc": base_m["mcc"], "f1_delta": 0.0})
    for label, pre in families.items():
        sub = [f for f in feats if not f.startswith(pre)]
        if len(sub) == len(feats) or len(sub) < 3:
            continue
        r = M.run_loso(df, sub, mdl, best_model_name, cfg.use_smote, cfg)
        m = M.classification_metrics(r["y_true"], r["y_pred"], r["proba"])
        rows.append({"removed": label, "n_features": len(sub),
                     "accuracy": m["accuracy"], "f1_weighted": m["f1_weighted"],
                     "mcc": m["mcc"],
                     "f1_delta": m["f1_weighted"] - base_m["f1_weighted"]})
        log.info("  ablation without %-14s f1=%.3f (delta %+.3f)",
                 label, m["f1_weighted"], rows[-1]["f1_delta"])
    return pd.DataFrame(rows).sort_values("f1_delta")


def baseline_scores(df, cfg):
    """Trivial baselines that any real model must beat.

    Reported because the absolute-threshold target is 57.9% Low: an accuracy in
    the high fifties is worth nothing on its own, so the paper needs the floor
    stated explicitly alongside the models.
    """
    from sklearn.model_selection import LeaveOneGroupOut
    y = df["target"].values
    groups = df["user_id"].values
    rows = []

    # (a) Global majority class, fitted on the training folds only.
    preds = np.empty(len(df), dtype=object)
    for tr, te in LeaveOneGroupOut().split(df, y, groups):
        preds[te] = pd.Series(y[tr]).mode().iloc[0]
    m = M.classification_metrics(y, preds)
    m.update({"baseline": "Majority class (LOSO)", "model": "DummyMajority"})
    rows.append(m)

    # (b) Persistence: tomorrow's class equals today's observed class. This is
    #     the strongest naive forecaster and the one reviewers will ask about.
    if "self_stress" in df.columns:
        from utils import ABS_BINS
        today = pd.cut(df["self_stress"], bins=list(ABS_BINS), labels=list(CLASS_NAMES))
        mask = today.notna().values
        m = M.classification_metrics(y[mask], today[mask].astype(object).values)
        m.update({"baseline": "Persistence (today's class)", "model": "Persistence"})
        rows.append(m)

    out = pd.DataFrame(rows)
    keep = ["baseline", "model", "accuracy", "f1_weighted", "f1_macro", "mcc",
            "kappa", "balanced_accuracy"]
    out = out[[c for c in keep if c in out.columns]].round(4)
    save_table(out, "table9_naive_baselines")
    for _, r in out.iterrows():
        log.info("baseline %-28s acc=%.3f f1=%.3f mcc=%.3f",
                 r["baseline"], r["accuracy"], r["f1_weighted"], r["mcc"])
    return out


def per_class_table(raw_store, best_by_exp):
    """Per-class precision / recall / F1 for the best model of each experiment."""
    from sklearn.metrics import classification_report
    rows = []
    for exp, mname in best_by_exp.items():
        res = raw_store[exp][mname]
        rep = classification_report(res["y_true"], res["y_pred"],
                                    labels=list(CLASS_NAMES), output_dict=True,
                                    zero_division=0)
        for cls in CLASS_NAMES:
            r = rep.get(cls, {})
            rows.append({"experiment": exp, "model": mname, "stress_class": cls,
                         "precision": round(r.get("precision", np.nan), 4),
                         "recall": round(r.get("recall", np.nan), 4),
                         "f1": round(r.get("f1-score", np.nan), 4),
                         "support": int(r.get("support", 0))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="SSAQS multimodal student-stress prediction pipeline")
    ap.add_argument("--task", choices=["classification", "regression"],
                    default="classification")
    ap.add_argument("--experiment",
                    choices=["self_report", "wearable", "multimodal", "all"],
                    default="all")
    ap.add_argument("--target-scheme", choices=["absolute", "personalized"],
                    default="absolute",
                    help="Primary target definition (default: absolute cut points)")
    ap.add_argument("--horizon", type=int, default=1,
                    help="Predict stress this many days ahead (default 1)")
    ap.add_argument("--output_dir", default=None, help="Override outputs/ location")
    ap.add_argument("--no-smote", action="store_true", help="Disable SMOTE entirely")
    ap.add_argument("--fast", action="store_true",
                    help="Skip the slowest models and the secondary target sweep")
    ap.add_argument("--skip-secondary", action="store_true",
                    help="Skip the personalized-target sensitivity analysis")
    ap.add_argument("--skip-tasks", action="store_true",
                    help="Skip the clinically-actionable task stage (spike / "
                         "direction / recovery)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    setup_logging()
    ensure_dirs()
    set_plot_style()
    set_seed(args.seed)

    cfg = Config(task=args.task, horizon=args.horizon,
                 target_scheme=args.target_scheme,
                 use_smote=not args.no_smote, fast=args.fast, seed=args.seed)
    experiments = EXPERIMENT_ORDER if args.experiment == "all" else [args.experiment]

    log.info("=" * 78)
    log.info("SSAQS multimodal stress prediction | task=%s | experiments=%s",
             cfg.task, ", ".join(experiments))
    log.info("Target: self-reported stress at day t+%d (next-day forecasting)", cfg.horizon)
    log.info("=" * 78)

    # --- 1. Data ----------------------------------------------------------
    raw = dl.build_dataset(cfg)
    with_targets = dl.make_targets(raw, cfg)
    df, feature_cols = fe.build_features(with_targets, cfg)

    # --- 2. Descriptive tables and figures --------------------------------
    table1_dataset_characteristics(raw, df, feature_cols, cfg)
    save_table(fe.feature_description_table(feature_cols), "table2_feature_descriptions")

    viz.plot_stress_anxiety_distribution(raw)
    viz.plot_temporal_trend(raw)
    viz.plot_compliance(raw)
    viz.plot_class_distribution(df)
    viz.plot_data_availability(with_targets)
    viz.plot_correlation_heatmap(df, feature_cols)

    if cfg.task == "regression":
        results, raw_store = run_all_experiments(df, feature_cols, cfg, experiments)
        save_table(results.round(4), "table3_regression_results")
        log.info("\n%s", results[["experiment", "model", "evaluation", "r2", "mae",
                                  "rmse"]].round(3).to_string(index=False))
        log.info("pipeline finished in %.1f min", (time.time() - t0) / 60)
        return

    # --- 3. Baselines and the three experiments ---------------------------
    baselines = baseline_scores(df, cfg)
    results, raw_store = run_all_experiments(df, feature_cols, cfg, experiments)
    table3_results(results)

    best_by_exp = {}
    for exp in raw_store:
        sub = results[(results["experiment"] == exp) & (results["evaluation"] == "LOSO")
                      & (results["smote"] == cfg.use_smote)]
        if sub.empty:
            sub = results[(results["experiment"] == exp) & (results["evaluation"] == "LOSO")]
        best_by_exp[exp] = sub.loc[sub["f1_weighted"].idxmax(), "model"]
    log.info("best model per experiment: %s", best_by_exp)

    # --- 4. Statistics ----------------------------------------------------
    stats = statistical_tests(raw_store, cfg)
    fr = stats["friedman"]
    save_table(pd.DataFrame([{
        "test": "Friedman (models, %s)" % stats["reference_experiment"],
        "statistic": fr["statistic"], "p_value": fr["p_value"],
        "significant": fr["significant"], "n_folds": fr["n_folds"]}]),
        "table7_friedman")
    if fr.get("nemenyi") is not None:
        save_table(fr["nemenyi"].round(4), "table7b_nemenyi_pairwise", index=True)
    if stats["pairwise"]:
        save_table(pd.DataFrame(stats["pairwise"]).round(4),
                   "table7c_pairwise_experiment_tests")

    pc = per_class_table(raw_store, best_by_exp)
    table4_best_models(results, stats, pc)

    # --- 5. Figures that need model output --------------------------------
    viz.plot_model_comparison(results[results["smote"] == cfg.use_smote], "accuracy",
                              "fig09_model_comparison_accuracy", baselines=baselines)
    viz.plot_model_comparison(results[results["smote"] == cfg.use_smote], "f1_weighted",
                              "fig09b_model_comparison_f1",
                              title="LOSO weighted F1 by model and modality group",
                              baselines=baselines)
    viz.plot_roc_curves(raw_store, best_by_exp)
    viz.plot_confusion_matrices(raw_store, best_by_exp)
    viz.plot_smote_ablation(results)
    viz.plot_experiment_summary(results[results["smote"] == cfg.use_smote])
    viz.plot_cv_distribution(stats["fold_matrix"])
    if fr["significant"] and fr.get("mean_rank"):
        cd = M.critical_difference(len(fr["mean_rank"]), fr["n_folds"])
        viz.plot_cd_diagram(fr["mean_rank"], cd, fr["n_folds"])

    # --- 6. Explainability -------------------------------------------------
    shap_top = None
    if "multimodal" in raw_store:
        try:
            import explainability as ex
            best_mm = best_by_exp["multimodal"]
            log.info("computing SHAP for the best multimodal model: %s", best_mm)
            shap_res = ex.compute_shap(df, feature_cols, best_mm, cfg)
            imp = ex.global_importance(shap_res)
            contrib = ex.modality_contribution(shap_res)
            per_cls = ex.per_class_importance(shap_res)
            shap_top = table5_shap(imp, contrib, per_cls)

            viz.plot_shap_bar(imp)
            viz.plot_shap_beeswarm(shap_res)
            viz.plot_modality_pie(contrib)
            viz.plot_shap_per_class(per_cls)
            viz.plot_shap_interaction(shap_res, ex.top_interaction_pair(shap_res))
            viz.plot_feature_boxplots(df, imp["feature"].head(8).tolist())
            viz.plot_pairplot(df, imp["feature"].head(5).tolist())

            import joblib
            joblib.dump({"model": shap_res["model"], "features": shap_res["features"],
                         "model_name": best_mm, "config": cfg.to_dict()},
                        MODEL_DIR / "best_multimodal_model.joblib")
            log.info("best model saved -> %s", MODEL_DIR / "best_multimodal_model.joblib")
        except Exception as exc:
            log.exception("SHAP stage failed: %s", exc)

    # --- 7. Ablation -------------------------------------------------------
    ablation = None
    if "multimodal" in raw_store and not cfg.fast:
        log.info("running leave-one-feature-group-out ablation ...")
        try:
            ablation = feature_group_ablation(df, feature_cols, cfg,
                                              best_by_exp["multimodal"])
        except Exception as exc:
            log.exception("ablation failed: %s", exc)
    table6_ablation(results, ablation)

    # --- 8. Secondary target (personalized) sensitivity analysis -----------
    if not (args.skip_secondary or cfg.fast):
        log.info("=" * 78)
        log.info("SECONDARY ANALYSIS: within-participant tertile target")
        log.info("=" * 78)
        try:
            cfg2 = Config(**{**cfg.to_dict(), "target_scheme": "personalized"})
            df2 = df[df["target_cls_personalized"].notna()].copy()
            df2["target"] = df2["target_cls_personalized"]
            res2, raw2 = run_all_experiments(df2, feature_cols, cfg2, experiments)
            res2["target_scheme"] = "personalized"
            save_table(res2.round(4), "table8_personalized_target_results")
            best2 = {e: res2[(res2["experiment"] == e) & (res2["evaluation"] == "LOSO")]
                     .sort_values("f1_weighted", ascending=False).iloc[0]["model"]
                     for e in raw2}
            viz.plot_model_comparison(res2[res2["smote"] == cfg2.use_smote], "f1_weighted",
                                      "fig21_personalized_target_comparison",
                                      title="Within-participant tertile target: LOSO weighted F1")
            viz.plot_confusion_matrices(raw2, best2, "fig22_confusion_personalized")
        except Exception as exc:
            log.exception("secondary analysis failed: %s", exc)

    # --- 9. Clinically-actionable tasks -------------------------------------
    # The level task is dominated by persistence, so it cannot show whether the
    # signals carry usable information. These three tasks can: persistence is
    # constant, and therefore has zero skill, on every one of them.
    task_res = het = incr = None
    if not args.skip_tasks:
        log.info("=" * 78)
        log.info("CLINICALLY-ACTIONABLE TASKS (persistence has no skill on these)")
        log.info("=" * 78)
        try:
            import clinical_tasks as ct
            save_table(ct.persistence_skill_scores(df).round(4),
                       "table10_persistence_skill")
            task_res, oof_store, y_store = ct.run_all_tasks(df, feature_cols, cfg,
                                                            cfg.use_smote)
            num = task_res.select_dtypes("number").columns
            task_res[num] = task_res[num].round(4)
            save_table(task_res, "table11_clinical_task_results")

            incr = ct.incremental_value(oof_store, y_store)
            if len(incr):
                save_table(incr, "table12_incremental_value_delong")

            het = ct.participant_heterogeneity(df, feature_cols, cfg, "spike",
                                               cfg.use_smote)
            if len(het):
                save_table(het.round(4), "table13_participant_heterogeneity")

            cov = ct.high_coverage_sensitivity(df, feature_cols, cfg, "spike",
                                               cfg.use_smote)
            if len(cov):
                save_table(cov, "table14_coverage_sensitivity")

            viz.plot_task_comparison(task_res)
            viz.plot_task_roc(oof_store, y_store, "spike")
            viz.plot_screening_utility(task_res, "spike")
            viz.plot_heterogeneity(het)
        except Exception as exc:
            log.exception("clinical task stage failed: %s", exc)

    # --- 10. Console summary -----------------------------------------------
    _print_summary(results, best_by_exp, stats, shap_top, cfg, t0, baselines,
                   task_res, incr)


def _print_summary(results, best_by_exp, stats, shap_top, cfg, t0, baselines=None,
                   task_res=None, incr=None):
    """Print the headline results table to the console."""
    d = results[(results["evaluation"] == "LOSO") & (results["smote"] == cfg.use_smote)]
    line = "=" * 86
    print("\n" + line)
    print("RESULTS SUMMARY - next-day stress classification, LOSO cross-validation")
    print(line)
    show = ["experiment", "model", "n_features", "accuracy", "f1_weighted",
            "auc_roc_ovr_weighted", "mcc", "kappa"]
    tbl = d[[c for c in show if c in d.columns]].copy()
    tbl["experiment"] = pd.Categorical(tbl["experiment"], EXPERIMENT_ORDER, ordered=True)
    tbl = tbl.sort_values(["experiment", "f1_weighted"], ascending=[True, False])
    print(tbl.round(3).to_string(index=False))

    if baselines is not None and len(baselines):
        print("\n" + "-" * 86)
        print("NAIVE BASELINES - the floor every model above must clear")
        print("-" * 86)
        for _, r in baselines.iterrows():
            print("  %-30s acc=%.3f  F1=%.3f  MCC=%.3f"
                  % (r["baseline"], r["accuracy"], r["f1_weighted"], r["mcc"]))

    print("\n" + "-" * 86)
    print("BEST MODEL PER EXPERIMENT")
    print("-" * 86)
    for exp in EXPERIMENT_ORDER:
        if exp not in best_by_exp:
            continue
        r = d[(d["experiment"] == exp) & (d["model"] == best_by_exp[exp])]
        if r.empty:
            continue
        r = r.iloc[0]
        print("  %-12s %-20s acc=%.3f  F1=%.3f  AUC=%.3f  MCC=%.3f"
              % (exp, r["model"], r["accuracy"], r["f1_weighted"],
                 r.get("auc_roc_ovr_weighted", np.nan), r["mcc"]))

    fr = stats["friedman"]
    print("\n" + "-" * 86)
    print("STATISTICAL TESTS")
    print("-" * 86)
    print("  Friedman across models (%s): chi2=%.3f, p=%.4g -> %s"
          % (stats["reference_experiment"], fr["statistic"], fr["p_value"],
             "significant" if fr["significant"] else "not significant"))
    for s in stats["pairwise"]:
        print("  %-34s %.3f -> %.3f (delta %+.3f), Wilcoxon p=%.4g  %s"
              % (s["comparison"], s["mean_a"], s["mean_b"], s["mean_diff"],
                 s["wilcoxon_p"], "SIGNIFICANT" if s["significant"] else "n.s."))

    if shap_top is not None:
        print("\n" + "-" * 86)
        print("TOP-5 SHAP FEATURES (best multimodal model)")
        print("-" * 86)
        for _, r in shap_top.head(5).iterrows():
            print("  %d. %-34s %-12s %.4f" % (r["rank"], r["feature"],
                                              r["modality"], r["mean_abs_shap"]))

    if task_res is not None and len(task_res):
        print("\n" + "-" * 86)
        print("CLINICALLY-ACTIONABLE TASKS - persistence scores AUC 0.500 on all of these")
        print("-" * 86)
        d2 = task_res.dropna(subset=["auc"])
        best2 = d2.loc[d2.groupby(["task", "experiment"])["auc"].idxmax()]
        for task in ["spike", "direction", "recovery"]:
            sub = best2[best2["task"] == task]
            if sub.empty:
                continue
            desc = sub["task_description"].iloc[0]
            print("\n  %s" % desc)
            print("    base rate %.1f%%  (n=%d)"
                  % (100 * sub["base_rate"].iloc[0], sub["n"].iloc[0]))
            for exp in EXPERIMENT_ORDER:
                r = sub[sub["experiment"] == exp]
                if r.empty:
                    continue
                r = r.iloc[0]
                print("    %-12s %-18s AUC=%.3f  AP=%.3f (%.1fx base)  "
                      "top-10%% recall=%.2f"
                      % (exp, r["model"], r["auc"], r["avg_precision"],
                         r.get("ap_over_base", np.nan), r["top10_recall"]))

    if incr is not None and len(incr):
        print("\n" + "-" * 86)
        print("INCREMENTAL VALUE OF WEARABLES OVER SELF-REPORT (DeLong)")
        print("-" * 86)
        for _, r in incr.iterrows():
            print("  [%-9s] %-26s diff %+.3f  p=%.4g  %s"
                  % (r["task"], r["comparison"], r["auc_difference"],
                     r["delong_p"], "SIGNIFICANT" if r["significant"] else "n.s."))

    print("\n" + line)
    print("outputs/figures | outputs/tables | outputs/models")
    print("pipeline completed in %.1f minutes" % ((time.time() - t0) / 60))
    log.info("pipeline completed in %.1f minutes", (time.time() - t0) / 60)
    print(line + "\n")


if __name__ == "__main__":
    main()
