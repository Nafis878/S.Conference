"""How identity leakage scales with cohort size, fingerprint strength and outcome ICC.

All runs use features with NO outcome information (true AUC = 0.500 by construction),
so any departure from 0.5 is protocol bias. The k-fold-minus-subject-wise gap is split
into two parts measured against the known truth:

    k-fold optimism        = AUC_kfold   - 0.5
    subject-wise pessimism = 0.5 - AUC_subject

Subject-wise validation uses GroupKFold(10) so that every cohort size has the same
number of fits; with no outcome signal this is a subject-disjoint split like LOSO.

Three one-factor sweeps around the SSAQS-like setting (30 participants x 70 days,
latent ICC 0.319, fingerprint SD sqrt(0.319/0.681) as in run_taxonomy.py):
  * cohort size        n_participants in {15, 30, 60, 120, 240}
  * fingerprint SD     person-level feature SD in {0, 0.25, 0.5, 0.68, 1.0, 1.5, 2.0}
  * outcome ICC        latent ICC in {0, 0.1, 0.2, 0.319, 0.5, 0.7}
Each configuration is run with 4 seeds.

Writes outputs/tables/table60_leakage_scaling_runs.csv and
outputs/tables/table61_leakage_scaling_summary.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

OUT = Path(__file__).resolve().parent / "outputs" / "tables"
FP0 = float(np.sqrt(0.319 / 0.681))
SEEDS = (1, 2, 3, 4)
N_DAYS = 70


def simulate(n_part, n_days, icc_out, fp_sd, n_feat=12, base_rate=0.30, seed=0):
    """Features = person intercept (fp_sd) + day noise; outcome = person base rate only."""
    rng = np.random.default_rng(seed)
    logit_sd = np.sqrt(icc_out / max(1e-9, 1 - icc_out)) * 1.8
    bl = np.log(base_rate / (1 - base_rate))
    X, y, g = [], [], []
    for u in range(n_part):
        person = rng.normal(0, fp_sd, n_feat) if fp_sd > 0 else np.zeros(n_feat)
        p = float(np.clip(1 / (1 + np.exp(-(bl + rng.normal(0, logit_sd)))), 0.05, 0.95))
        yy = (rng.random(n_days) < p).astype(int)
        xx = person[None, :] + rng.normal(0, 1, (n_days, n_feat))
        X.append(xx); y.append(yy); g.append(np.full(n_days, u))
    return np.vstack(X), np.concatenate(y), np.concatenate(g)


def outcome_icc(y, g):
    """One-way random-effects ICC of the realised binary outcome."""
    df = pd.DataFrame({"y": y, "g": g}); gr = df.groupby("g").y
    means, ns = gr.mean(), gr.size(); N, k = len(y), len(ns); grand = y.mean()
    msb = (ns * (means - grand) ** 2).sum() / (k - 1)
    msw = gr.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum() / (N - k)
    n0 = (N - (ns ** 2).sum() / N) / (k - 1)
    vb = max(0.0, (msb - msw) / n0)
    return vb / (vb + msw)


def score(X, y, g, seed):
    out = {}
    for name, splits in (("kfold", StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y)),
                         ("subject", GroupKFold(10).split(X, y, g))):
        p = np.zeros(len(y))
        for tr, te in splits:
            m = RandomForestClassifier(n_estimators=100, min_samples_leaf=3,
                                       random_state=seed, n_jobs=2)
            m.fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        out["auc_" + name] = roc_auc_score(y, p)
    return out


def main():
    configs = ([("cohort_size", dict(n_part=n, icc_out=0.319, fp_sd=FP0), n) for n in (15, 30, 60, 120, 240)]
               + [("fingerprint_sd", dict(n_part=30, icc_out=0.319, fp_sd=f), f)
                  for f in (0.0, 0.25, 0.5, FP0, 1.0, 1.5, 2.0)]
               + [("latent_icc", dict(n_part=30, icc_out=c, fp_sd=FP0), c)
                  for c in (0.0, 0.1, 0.2, 0.319, 0.5, 0.7)])
    rows = []
    for sweep, kw, value in configs:
        for s in SEEDS:
            X, y, g = simulate(n_days=N_DAYS, seed=s, **kw)
            r = score(X, y, g, s)
            rows.append({"sweep": sweep, "value": round(float(value), 3), "seed": s,
                         "n_participants": kw["n_part"], "fingerprint_sd": round(kw["fp_sd"], 3),
                         "latent_icc": kw["icc_out"], "outcome_icc": outcome_icc(y, g),
                         **r, "kfold_optimism": r["auc_kfold"] - 0.5,
                         "subject_pessimism": 0.5 - r["auc_subject"],
                         "gap": r["auc_kfold"] - r["auc_subject"]})
            print(sweep, value, s, {k: round(v, 3) for k, v in r.items()}, flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "table60_leakage_scaling_runs.csv", index=False)
    summ = (runs.groupby(["sweep", "value"], sort=False)
                .agg(n_participants=("n_participants", "first"),
                     fingerprint_sd=("fingerprint_sd", "first"),
                     outcome_icc=("outcome_icc", "mean"),
                     auc_kfold=("auc_kfold", "mean"), auc_kfold_sd=("auc_kfold", "std"),
                     auc_subject=("auc_subject", "mean"), auc_subject_sd=("auc_subject", "std"),
                     kfold_optimism=("kfold_optimism", "mean"),
                     subject_pessimism=("subject_pessimism", "mean"),
                     gap=("gap", "mean"), gap_sd=("gap", "std"))
                .round(4).reset_index())
    summ.to_csv(OUT / "table61_leakage_scaling_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
