# Experimental log (PaperOrchestra `experimental_log.md`)

Every number below is copied from `outputs/tables/*.csv` in this repository (file named per block).

## Data (table1, table44)
- SSAQS: 35 undergraduates, 2 universities, Feb 14 - Jul 9 2025, Fitbit Inspire 3; daily stress/anxiety 0-100. Modelling cohort 31 participants, 2,053 next-day pairs (of 3,132 questionnaire days). Mean stress 33.23 (SD 25.69). Classes (absolute cuts 33/66): Low 57.9%, Medium 27.5%, High 14.6%. Coverage: HRV 54.5%, sleep 50.2%, steps 73.9%, activity 74.9%, SpO2 64.5%, Fitbit stress 40.0%.
- LifeSnaps: 71 participants, Fitbit Sense, Apr 2021 - Jan 2022; binary SEMA TENSE/ANXIOUS (21.9% positive). Modelling cohort 49 participants, 1,992 pairs.
- Preprocessing: per-stream timezone resolution (activity/oxygen/sleep/steps are UTC, HRV local); SpO2 sentinel 50.0 removed (19.3% of 978k readings), 70-100% window kept.

## Level task, LOSO (table9, table3)
| Method | Acc | F1w | MCC |
| Majority | 0.579 | 0.425 | 0.000 |
| Persistence | 0.666 | 0.667 | 0.414 |
| Best self-report (SVM-RBF, SMOTE) | 0.652 | 0.654 | 0.393 |
| Best wearable (RF, SMOTE) | 0.510 | 0.488 | 0.080 |
| Best multimodal (RF) | 0.666 | 0.638 | 0.368 |  (README lists RF-SMOTE 0.657/0.654/0.390)
Lag-1 autocorrelation of stress rho = 0.598.

## Wearables degrade (spike onset, cut 67; n=1,756, 136 events, base rate 7.7%) (table12/table33)
LR self-report 0.777 vs multimodal 0.707, DeLong p<1e-5; XGBoost 0.771 vs 0.730 p=0.008; LightGBM 0.767 vs 0.735 p=0.013.
Threshold sweep (LR, AUC self-report / wearable / multimodal; DeLong p for multimodal vs self-report):
55: 0.749/0.523/0.715 p=0.017; 60: 0.770/0.536/0.720 p=4.1e-4; 65: 0.781/0.586/0.722 p=1e-5; 67: 0.777/0.594/0.707 p<1e-5; 70: 0.813/0.609/0.736 p<1e-5; 75: 0.818/0.613/0.741 p<1e-5; 80: 0.844/0.547/0.773 p=5e-5.
Ablation (table27, multimodal 0.7067): removing SpO2 +0.017, Fitbit stress +0.010, activity +0.009, sleep +0.008, HRV +0.002, steps +0.001; removing self-report -0.055.
Coverage (table14): wearable-only AUC all days 0.592, <=2 families missing 0.556, complete-sensor days 0.537.
Heterogeneity (table13): wearables help 10 of 25 evaluable participants, median gain 0.000.
Decision curve (table35): multimodal LR useful only pt 0.04-0.195, net benefit -0.001 at pt 0.20; self-report useful 0.02-0.495.

## Transition tasks (table11, no SMOTE best) — persistence constant => AUC 0.500
Spike onset n=1,756 base 7.7%: self-report 0.777, wearable 0.592, multimodal 0.768.
Direction of change n=2,053 base 46.8%: 0.731 / 0.531 / 0.714.
Recovery from high n=297 base 45.1%: 0.749 / 0.627 / 0.765.
Top-10% of student-days captures 37.5% of spikes (3.74x random).

## Protocol comparison (table36/37, RF multimodal, same data/features/seed)
Within-subject 0.722 (+5.5 pp; MCC +0.116), random 10-fold 0.704 (+3.8), 5-fold 0.699 (+3.2), 80/20 split 0.693 (+2.7), LOSO 0.667. Inflation positive in 15/16 model x protocol comparisons.

## Predictability budget (table48/49)
var_between 223.4, var_within 446.6, ICC 0.333 (0.319 in simulation setting), median AR(1) phi 0.395 (0.334 reported elsewhere for a different estimator; use 0.395 from table48). Shares: between-person 33.3%, within-person autocorrelation 10.4%, unexplained 56.3%.

## Identity leakage (table59/51/52)
| Feature set | true AUC | 10-fold AUC | LOSO AUC | gap |
| Real wearable features | unknown | 0.824 | 0.568 | +0.256 |
| Real, days shuffled within participant | 0.500 | 0.772 | 0.595 | +0.177 |
| Synthetic identity-only | 0.500 | 0.722 (sd 0.032) | 0.515 (sd 0.065) | +0.207 |
Synthetic 10-fold MCC 0.092 vs LOSO 0.006.

## Inflation vs true effect (table58; 30 participants x 70 days, ICC 0.319)
effect SD: kfold / LOSO / inflation / % spurious
0.00: 0.580/0.472/0.108/135; 0.10: 0.596/0.495/0.101/105; 0.20: 0.649/0.568/0.081/54; 0.30: 0.712/0.644/0.067/32; 0.50: 0.823/0.777/0.046/14; 0.75: 0.918/0.889/0.029/7; 1.00: 0.967/0.952/0.014/3; 1.50: 0.997/0.995/0.002/0.4; 2.00: 1.000/1.000/0.000/0.

## Replication, LifeSnaps (table41/42/43)
Persistence: acc 0.740, MCC 0.240, AUC 0.620. LR: self-report AUC 0.700 MCC 0.212; wearable 0.487 MCC 0.014; multimodal 0.673. RF: self-report 0.695 MCC 0.224 acc 0.792; wearable 0.440 MCC 0.000; multimodal 0.680. Majority baseline acc 0.781.
Degradation: LR -0.027 p=0.0011; RF -0.014 p=0.161.
Verdict: C1 replicates on MCC (0.240 vs 0.224), not on AUC (0.620 vs 0.700).

## Secondary: HARP personalised model
Best variant AUC 0.802 vs 0.777 (+0.025, DeLong p=0.0096, bootstrap CI [+0.008,+0.045]); per-participant AUC worse (0.649 vs 0.668; 7/25 improve; p=0.10); would not survive correction over ~50 comparisons.
Power (table23; 136 events): +0.01 AUC 13.5%, +0.02 55.8%, +0.03 86.5% => MDE ~0.03 AUC.

## Literature audit (table39)
Abd-Alrazaq et al. 2024: 19 studies, 37 estimates, pooled 0.856 (95% CI 0.698-0.934); naive baseline reported in 0/19; k-fold 11/19, split 6/19.

## Leakage scaling (table60/61; run_leakage_scaling.py) — features with NO outcome signal, true AUC 0.500
RF (100 trees), random stratified 10-fold vs subject-disjoint GroupKFold(10); 70 days/participant; 4 seeds.
Reference (30 participants, latent ICC 0.319 -> realised outcome ICC 0.254, fingerprint SD 0.684): k-fold 0.595, subject 0.481, gap 0.114 (optimism 0.095, pessimism 0.019).
Cohort size 15/30/60/120/240: k-fold optimism 0.128/0.095/0.069/0.052/0.031; gap 0.160/0.114/0.083/0.055/0.038.
Fingerprint SD 0/0.25/0.5/0.68/1.0/1.5/2.0: gap 0.029/0.044/0.072/0.114/0.169/0.226/0.252.
Realised outcome ICC 0/0.08/0.17/0.25/0.39/0.52: gap -0.006/0.044/0.081/0.114/0.157/0.185.
