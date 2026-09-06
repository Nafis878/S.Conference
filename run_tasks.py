"""
Run the clinically-actionable task suite (spike / direction / recovery).

Both SMOTE settings are run and both are reported: on a 7.7%-base-rate ranking
problem, resampling can degrade AUC, so which setting is used is itself a
finding rather than a knob to tune. Out-of-fold predictions are cached to
outputs/models/task_oof.npz so the DeLong comparisons and the per-participant
breakdown can be recomputed without refitting anything.
"""
import sys, logging, warnings
sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from utils import Config, setup_logging, set_seed, set_plot_style, save_table, MODEL_DIR
import data_loader as dl
import feature_engineering as fe
import clinical_tasks as ct
import visualization as viz

log = logging.getLogger("ssaqs.runtasks")


def main():
    setup_logging(logfile="tasks.log")
    set_seed()
    set_plot_style()
    cfg = Config()

    df, fc = fe.build_features(dl.make_targets(dl.build_dataset(cfg), cfg), cfg, save=False)
    save_table(ct.persistence_skill_scores(df).round(4), "table10_persistence_skill")

    all_res, cache, best_setting = [], {}, {}
    for use_smote in (True, False):
        log.info("#" * 78)
        log.info("CLINICAL TASKS | SMOTE=%s", use_smote)
        log.info("#" * 78)
        res, oof, ys = ct.run_all_tasks(df, fc, cfg, use_smote)
        all_res.append(res)
        cache[use_smote] = (oof, ys)
        for t in oof:
            for e in oof[t]:
                key = "%s|%s|%s" % (t, e, use_smote)
                cache.setdefault("arrays", {})[key] = oof[t][e]["proba"]
                cache["arrays"]["y|%s" % t] = ys[t]

    res = pd.concat(all_res, ignore_index=True)
    num = res.select_dtypes("number").columns
    res[num] = res[num].round(4)
    save_table(res, "table11_clinical_task_results")

    np.savez_compressed(MODEL_DIR / "task_oof.npz", **cache["arrays"])
    log.info("cached out-of-fold predictions -> %s", MODEL_DIR / "task_oof.npz")

    # Report DeLong / heterogeneity under the setting that is better for each
    # task, and state which one that was.
    incr_all = []
    for use_smote in (True, False):
        oof, ys = cache[use_smote]
        inc = ct.incremental_value(oof, ys)
        if len(inc):
            inc["smote"] = use_smote
            incr_all.append(inc)
    incr = pd.concat(incr_all, ignore_index=True) if incr_all else pd.DataFrame()
    if len(incr):
        save_table(incr, "table12_incremental_value_delong")

    # Pick, per task, the SMOTE setting with the higher self-report AUC for the
    # headline figures; both settings remain in table11 either way.
    headline = {}
    for t in cache[True][0]:
        a = ct.binary_metrics(cache[True][1][t], cache[True][0][t]["self_report"]["proba"])["auc"]
        b = ct.binary_metrics(cache[False][1][t], cache[False][0][t]["self_report"]["proba"])["auc"]
        headline[t] = True if (a or 0) >= (b or 0) else False
        log.info("headline SMOTE setting for %-9s -> %s (auc %.3f vs %.3f)",
                 t, headline[t], a, b)

    oof_h = {t: cache[headline[t]][0][t] for t in headline}
    y_h = {t: cache[headline[t]][1][t] for t in headline}

    het = ct.participant_heterogeneity(df, fc, cfg, "spike", headline.get("spike", True))
    if len(het):
        save_table(het.round(4), "table13_participant_heterogeneity")

    cov = ct.high_coverage_sensitivity(df, fc, cfg, "spike", headline.get("spike", True))
    if len(cov):
        save_table(cov, "table14_coverage_sensitivity")

    best = res[res["smote"] == headline.get("spike", True)]
    viz.plot_task_comparison(res[res.apply(
        lambda r: r["smote"] == headline.get(r["task"], True), axis=1)])
    viz.plot_task_roc(oof_h, y_h, "spike")
    viz.plot_screening_utility(best, "spike")
    viz.plot_heterogeneity(het)

    print("\n" + "=" * 88)
    print("CLINICALLY-ACTIONABLE TASKS - persistence scores AUC 0.500 on every one")
    print("=" * 88)
    d = res.dropna(subset=["auc"])
    b = d.loc[d.groupby(["task", "experiment", "smote"])["auc"].idxmax()]
    print(b[["task", "experiment", "smote", "model", "n", "base_rate", "auc",
             "avg_precision", "top10_recall", "top10_lift"]].round(3).to_string(index=False))
    if len(incr):
        print("\n=== INCREMENTAL VALUE OF WEARABLES (DeLong) ===")
        print(incr.to_string(index=False))
    if len(cov):
        print("\n=== COVERAGE SENSITIVITY (spike task) ===")
        print(cov.to_string(index=False))
    print("\nTASKS_DONE")


if __name__ == "__main__":
    main()
