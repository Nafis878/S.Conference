# Idea (PaperOrchestra `idea_sparse.md`)

## Problem
Wearable-AI stress prediction reports high accuracy (a 2024 JMIR meta-analysis pools 0.856 over 37 estimates / 19 studies), yet no included study reports a naive baseline and ~90% (17/19) use participant-mixing validation (k-fold 11/19, random split 6/19). Daily affect is autocorrelated, and consumer-wearable features are strongly person-specific.

## Hypothesis
For next-day, in-the-wild affect forecasting (task C), (H1) a parameter-free persistence rule ("tomorrow = today") matches tuned classifiers; (H2) consumer-wearable features add no signal and degrade prediction under subject-wise validation; (H3) participant-mixing validation lets person-specific features act as an identity lookup, so a model inherits the between-person variance share and reports published-range AUC from features with no outcome information; (H4) protocol inflation shrinks monotonically as the true effect grows, reconciling the argument with lab benchmarks such as WESAD.

## Method
1. Next-day target: only calendar-adjacent (t, t+1) participant-day pairs; leakage guard (no feature correlates >0.95 with target).
2. Baselines: majority class; persistence (tomorrow's class = today's).
3. Evaluation: Leave-One-Subject-Out (LOSO) primary; pooled out-of-fold predictions; scaling and SMOTE inside the CV pipeline; right-closed rolling features; expanding (past-only) within-person normalisation.
4. Feature groups: self-report (30), wearable (77), multimodal (117 = both + cross-modal).
5. Learners: LR (L2), RF (200 trees), XGBoost, SVM-RBF, LightGBM, MLP (128-64). Seed 42.
6. Predictability budget: random-intercept variance decomposition y_it = mu + b_i + e_it; ICC = var(b)/(var(b)+var(e)); within-person AR(1) phi per participant; shares between-person / autocorrelation / unexplained.
7. Identity-leakage experiment: (i) real wearable features under 10-fold vs LOSO; (ii) real features with days shuffled within participant (destroys day-level information, keeps person-level structure); (iii) synthetic features generated from participant identity only, with no reference to stress (true AUC 0.5 by construction).
8. Inflation simulation: 30 participants x 70 days, ICC fixed at 0.319; features carry a participant intercept and the outcome a participant base rate; sweep the true feature-outcome effect size; compare 10-fold vs LOSO AUC.
9. Statistics: DeLong for correlated AUCs; Friedman/Nemenyi; Wilcoxon; bootstrap CIs; decision-curve analysis; simulation power analysis.
10. Replication on an independent cohort (LifeSnaps) with a different device and a binary affect instrument.
11. Deliverable: a six-item reporting standard and an open diagnostic package (persistence-check).

## Scope statement
All claims concern task C (next-day in-the-wild forecasting from consumer devices). No claim is made about acute laboratory stress detection (task A), where both protocols agree.
