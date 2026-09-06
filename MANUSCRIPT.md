# The Standard Protocol Invents the Signal It Reports: A Persistence-Anchored Re-Evaluation of Wearable Affect Forecasting

---

## Abstract

**Background.** A published meta-analysis of wearable AI for student stress detection reports a pooled accuracy of 0.856 across 37 estimates from 19 studies. In that same review, the number of studies reporting any naive, majority-class, persistence, or chance-level baseline is zero, and approximately 90% used validation protocols that place the same participant in both training and test data.

**Objective.** To determine what remains of wearable affect prediction when naive baselines are reported and subject-wise validation is enforced, and to characterise the mechanism by which the standard protocol produces its results.

**Methods.** We re-evaluated next-day affect forecasting on two independent consumer-wearable cohorts: SSAQS (31 participants, Fitbit Inspire 3, 2,053 participant-days) and LifeSnaps (49 participants, Fitbit Sense, 1,992 participant-days). Six classifiers were evaluated under Leave-One-Subject-Out cross-validation across three feature groups (self-report, wearable, multimodal), with a parameter-free persistence baseline ("tomorrow = today") reported throughout. We further conducted a variance decomposition, a controlled protocol comparison, and a leakage experiment using features generated with provably zero relationship to the outcome.

**Results.** Persistence attained accuracy 0.666 and MCC 0.414, matching or exceeding all six tuned classifiers (best MCC 0.393). Adding wearable features significantly *degraded* prediction relative to self-report alone in every learner tested (Logistic Regression 0.777→0.707, DeLong *p* < 1e-5), at all seven decision thresholds from 55 to 80, and in both cohorts. Wearable-only prediction was at or below chance (SSAQS AUC 0.555; LifeSnaps 0.487). A variance decomposition attributed 33.3% of daily stress variance to between-person differences, 10.4% to within-person autocorrelation, and 56.3% to unexplained day-to-day variation. Under random 10-fold validation, identical real wearable features scored AUC 0.824 versus 0.568 under subject-wise validation — a gap of 0.256. On synthetic features generated independently of the outcome (true AUC 0.500 by construction), 10-fold reported AUC 0.722.

**Conclusions.** For next-day in-the-wild affect forecasting from consumer wearables, physiological features contribute nothing detectable and frequently degrade performance. The between-person variance share, combined with the strongly person-specific nature of wearable features, is sufficient to explain how participant-mixing validation manufactures results in the published range from features containing no signal. We provide a six-item reporting standard and a reusable diagnostic package.

**Keywords:** wearable computing, affective computing, data leakage, cross-validation, reproducibility, stress prediction

---

## 1. Introduction

Consumer wearables are widely proposed as instruments for continuous mental-health monitoring. The supporting literature is encouraging: a 2024 systematic review and meta-analysis of wearable AI for stress detection among students reports a pooled accuracy of 0.856 (95% CI 0.698–0.934) across 37 accuracy estimates.

Two features of that literature warrant scrutiny before those numbers are taken at face value.

First, **no baseline is reported**. The review records no majority-class, naive, persistence, or chance-level comparison in any included study. This matters acutely for affect, because daily affect is autocorrelated: a rule that simply repeats yesterday's value is a strong predictor requiring no model, no sensor, and no parameters.

Second, **validation is predominantly participant-mixing**. Of 19 studies, 11 used k-fold cross-validation and 6 a random train/test split — approximately 90% employed protocols in which the same participant may appear in both training and test data. Saeb et al. showed that record-wise cross-validation "massively overestimates" accuracy in wearable clinical prediction, and that roughly half of such studies use it.

This paper asks what survives when both omissions are corrected, and — more importantly — characterises *why* the standard protocol produces the results it does.

### 1.1 Contributions

1. **A two-cohort negative result.** On independent Fitbit cohorts, persistence matches or beats six tuned classifiers, and wearable features significantly degrade prediction. Robust to decision threshold, sensor coverage, class definition, and per-participant heterogeneity.
2. **A predictability budget.** A variance decomposition bounding what any sensor could contribute, independent of device.
3. **The identity-leakage mechanism.** A demonstration that participant-mixing validation manufactures up to +0.26 AUC from features carrying no outcome information, sufficient to explain published effect sizes.
4. **A task taxonomy.** Distinguishing acute laboratory detection, same-moment in-the-wild detection, and next-day forecasting, and showing that protocol error scales inversely with true effect size.
5. **A reporting standard and diagnostic package** (`persistence-check`), so the checks can be adopted rather than merely recommended.

---

## 2. Scope: a task taxonomy

The literature pools tasks of fundamentally different difficulty under the single heading of "stress detection." We distinguish three.

| | Task | True effect | Protocol-inflation risk | This paper |
|---|---|---|---|---|
| **A** | Acute laboratory detection (induced stressor, time-locked physiology) | Large | Low — the real effect dominates | Does **not** apply |
| **B** | Same-moment in-the-wild detection | Small–moderate, confounded | Moderate | Partially |
| **C** | Next-day in-the-wild forecasting | Near zero for wearables | **Severe** | **All claims scoped here** |

This distinction is not rhetorical. WESAD, the canonical task-A benchmark, reports ~93% accuracy under *both* subject-wise and 10-fold validation: the protocol choice barely matters there, because an induced stressor produces a large, genuine physiological response. That is not a counterexample to our argument but a prediction of it. Where the true effect is large, both protocols recover it and leakage is a rounding error; where the true effect is near zero, leakage is the entire result. Section 6 demonstrates this relationship by simulation.

Every claim in this paper concerns task C. We make no claim that wearables fail to detect acute laboratory stress; the evidence is that they succeed.

---

## 3. Data

**SSAQS** (Garcia-Ceja et al., 2026; Zenodo 10.5281/zenodo.18706837). 35 undergraduates at two Mexican universities, February–July 2025. Daily self-reported stress and anxiety (0–100) plus Fitbit Inspire 3 streams: HRV, sleep, SpO2, Fitbit stress score, activity level, steps. 32 participants have Fitbit data.

**LifeSnaps** (Yfantidou et al., 2022; Zenodo 10.5281/zenodo.7229547). 71 participants, Fitbit Sense, April 2021–January 2022, with daily ecological momentary assessment. Affect is recorded as a binary SEMA item (TENSE/ANXIOUS), a different instrument from the SSAQS scale — a limitation for exact comparability and a strength for generality.

### 3.1 Preprocessing decisions

Five decisions materially shape the results and are enforced in code:

1. **Next-day target.** Self-report features include day-*t* stress, which *is* the day-*t* label; with a same-day target the self-report experiment becomes an identity mapping. Only calendar-adjacent (*t*, *t*+1) pairs are used: 2,754 of 3,132 participant-days. A leakage guard asserts no feature correlates above 0.95 with the target (highest observed 0.618).
2. **Per-stream timezone resolution.** `activity_level`, `oxygen`, `sleep` and `steps` carry a `Z` suffix and are true UTC; `hrv.csv` is naive local time. Verified from diurnal profiles: after a −6 h shift, steps bottom out at 01:00–04:00 local and SpO2 sampling peaks at 00:00–05:00 (Fitbit samples SpO2 during sleep), while raw HRV already clusters 22:00–08:00. Ignoring this misassigns ~25% of each day's sensor data.
3. **SpO2 filtering.** Exactly 50.0 is a device failure sentinel (19.3% of 978k readings). A 95–100% window — a common convention — would discard 71% of readings; the cohort median is 92.4%. We retain 70–100%.
4. **A common cohort.** Coverage is uneven (74% steps, 54% HRV, 50% sleep, 40% Fitbit stress). All experiments are scored on identical rows (2,053 participant-days, 31 participants), with within-participant imputation and per-family missingness indicators.
5. **Two target definitions.** Mean stress ranges 12.1–89.2 across students. Absolute cut points are primary; within-participant tertiles are reported as sensitivity.

---

## 4. Methods

**Evaluation.** Leave-One-Subject-Out cross-validation is primary. Because many LOSO folds contain only one or two classes, headline metrics are computed on pooled out-of-fold predictions; per-fold accuracy provides the paired sample for significance testing.

**Leakage control.** Scaling and SMOTE are fitted inside the cross-validation pipeline. Rolling features are right-closed at day *t*; within-participant normalisation uses expanding (past-only) statistics.

**Models.** Logistic Regression (L2), Random Forest (200 trees), XGBoost, SVM (RBF), LightGBM, MLP (128→64). Seed 42 throughout.

**Baselines.** A majority-class baseline and a persistence baseline ("tomorrow's class = today's"), both parameter-free.

**Statistics.** Friedman with Nemenyi post-hoc across models; Wilcoxon signed-rank for paired comparisons; DeLong for correlated AUCs (validated against scikit-learn to six decimals); bootstrap confidence intervals for average precision; simulation-based power analysis.

---

## 5. Results

### 5.1 Persistence matches or beats every tuned model

| Level task (LOSO) | Accuracy | F1 (w) | MCC |
|---|---|---|---|
| Majority class | 0.579 | 0.425 | 0.000 |
| **Persistence** | **0.666** | **0.667** | **0.414** |
| Best self-report (SVM-RBF) | 0.652 | 0.654 | 0.393 |
| Best wearable (Random Forest) | 0.510 | 0.488 | 0.080 |
| Best multimodal (Random Forest) | 0.657 | 0.654 | 0.390 |

No model beats persistence on MCC. Daily stress is autocorrelated (ρ = 0.598), so this benchmark rewards echoing yesterday.

### 5.2 Wearables significantly degrade prediction

Holding the learner fixed and substituting multimodal for self-report features on the spike-onset task:

| Learner | Self-report | Multimodal | DeLong *p* |
|---|---|---|---|
| Logistic Regression | 0.777 | 0.707 | **< 1e-5** |
| XGBoost | 0.771 | 0.730 | 0.008 |
| LightGBM | 0.767 | 0.735 | 0.013 |

Five independent checks agree:

- **Threshold sensitivity.** At every cut point from 55 to 80, multimodal is worse, significant at all seven (*p* = 0.017 → <1e-5); the effect *grows* with threshold.
- **Feature ablation.** Removing *every* wearable family improves AUC (SpO2 +0.017, Fitbit stress +0.010, Activity +0.009, Sleep +0.008); removing self-report costs −0.055.
- **Not a coverage artifact.** Restricting to complete-sensor days makes wearables *worse* (0.592 → 0.537).
- **Not a hidden subgroup.** Wearables help 10 of 25 participants; median gain +0.000.
- **Clinical utility.** Decision-curve analysis shows multimodal is useful only over pt 0.04–0.20 and has *negative* net benefit above pt = 0.20.

### 5.3 What is predictable: transitions, not levels

Persistence is constant, and therefore has zero skill, on tasks defined by change:

| Task | n | Base rate | Persistence | Self-report | Wearable | Multimodal |
|---|---|---|---|---|---|---|
| Spike onset | 1,756 | 7.7% | 0.500 | **0.777** | 0.592 | 0.768 |
| Direction of change | 2,053 | 46.8% | 0.500 | **0.731** | 0.531 | 0.714 |
| Recovery from high | 297 | 45.1% | 0.500 | 0.749 | 0.627 | **0.765** |

Flagging the highest-risk 10% of student-days captures 37.5% of spikes — 3.74× better than random. All three tasks were pre-specified before being run and all three are reported.

### 5.4 External validation

| | SSAQS | LifeSnaps |
|---|---|---|
| Participants / pairs | 31 / 2,053 | 49 / 1,992 |
| Device | Fitbit Inspire 3 | Fitbit Sense |
| Target | stress 0–100 (3-class) | TENSE/ANXIOUS (binary) |
| **Wearable-only AUC** | **0.555** | **0.487** |
| Self-report AUC | 0.787 | 0.700 |
| Multimodal AUC | 0.793 | 0.673 |

Wearable-only prediction is at or below chance in both cohorts. Adding wearables degrades AUC in both LifeSnaps learners (LR −0.027, *p* = 0.0011; RF −0.014, *p* = 0.161). Persistence again beats the tuned models on MCC (0.240 vs 0.224), though **not** on ranking (AUC 0.620 vs 0.700) — a partial replication we report as such. The LifeSnaps majority baseline is 0.781 and the best model reaches 0.792: a 1.1-point gain that would appear impressive reported alone.

---

## 6. Why: the predictability budget and identity leakage

### 6.1 The predictability budget

Decomposing daily stress variance bounds what any sensor could contribute:

| Component | Share | Reachable under LOSO? | Under k-fold? |
|---|---|---|---|
| Between-person (who the participant is) | **33.3%** | No | **Yes** |
| Within-person autocorrelation | 10.4% | Yes, without a model | Yes |
| Unexplained day-to-day variation | **56.3%** | *The only share available to a sensor* | Same |

ICC = 0.319; median within-person AR(1) φ = 0.334.

### 6.2 The identity-leakage mechanism

The between-person share is large and, critically, *reachable under participant-mixing validation*. Wearable features are strongly person-specific — resting heart rate, habitual step count, sleep duration — and therefore function as a **participant fingerprint**. A model can infer which person a row belongs to and inherit the between-person variance share without any relationship to the outcome's daily dynamics.

| Feature set | True AUC | 10-fold AUC | LOSO AUC | Leakage |
|---|---|---|---|---|
| **Real wearable features (unmodified)** | unknown | **0.824** | **0.568** | **+0.256** |
| Real wearables, days shuffled within participant | 0.500 | 0.772 | 0.595 | +0.177 |
| Synthetic, participant identity only | **0.500** | **0.722** | 0.515 | +0.207 |

The third row is the controlled demonstration: features generated *without reference to any stress value*, whose true AUC is 0.500 by construction, yield AUC 0.722 under the field's standard protocol. The first row is its consequence: identical real wearable features score 0.824 under 10-fold — within the published range — and 0.568, near chance, under subject-wise validation.

This is a **sufficiency** argument. It establishes that the protocol alone can produce results in the published range from features containing no signal. It does *not* prove that any particular published result is spurious; that would require re-running each study on its own data.

### 6.3 Protocol error scales inversely with true effect size

We simulated cohorts (30 participants × 70 days) holding the participant
structure fixed at the measured ICC of 0.319 and sweeping the true
feature–outcome effect size. Both person-level structures present in the real
data are reproduced: features carry a participant-specific intercept, *and* the
outcome carries a participant-specific base rate — the chain
features → identity → outcome on which leakage depends.

| True effect (SD) | 10-fold AUC | LOSO AUC | Inflation | % of k-fold gain that is spurious |
|---|---|---|---|---|
| **0.00** | 0.580 | 0.472 | **+0.108** | **135%** |
| 0.10 | 0.596 | 0.495 | +0.101 | 105% |
| 0.20 | 0.649 | 0.568 | +0.081 | 54% |
| 0.30 | 0.712 | 0.644 | +0.067 | 32% |
| 0.50 | 0.823 | 0.777 | +0.046 | 14% |
| 0.75 | 0.918 | 0.889 | +0.029 | 7% |
| **1.00** | 0.967 | 0.952 | **+0.014** | **3%** |
| 1.50 | 0.997 | 0.995 | +0.002 | 0.4% |
| ≥2.00 | 1.000 | 1.000 | 0.000 | 0% |

The relationship is monotonic. When the true effect is near zero, essentially the
entire apparent result is artifact (at effect 0.00 the figure exceeds 100%
because LOSO falls marginally below chance). By an effect of 1.0 SD the two
protocols agree to within 0.014 AUC.

This reconciles our findings with task-A benchmarks such as WESAD, where
subject-wise and 10-fold validation both report ~93% and the protocol choice
demonstrably does not matter. It also localises the problem precisely:
**protocol error is harmless where the effect is strong and fatal where it is
weak.** A meta-analysis that pools both into a single accuracy figure therefore
inherits the artifact from its weakest-effect studies while appearing to be
corroborated by its strongest.

---

## 7. A personalised model, and its limits

We developed HARP, a hierarchical anchored residual predictor motivated by the observation that persistence is a perfectly personalised zero-parameter model whose implicit autoregressive coefficient of 1.0 is mis-specified (measured median φ = 0.395; all 31 participants below 0.9). HARP replaces this with an empirical-Bayes personal anchor and, for threshold tasks, standardises the distance to the cut point by each participant's own predictive scale.

Its best variant attains AUC 0.802 versus 0.777 for the strongest single baseline (+0.025, DeLong *p* = 0.0096, bootstrap CI [+0.008, +0.045]). We nonetheless report it as a secondary contribution, for three reasons stated plainly: the gain is **between-person, not within-person** (per-participant AUC is *worse*: 0.649 vs 0.668, 7/25 improving, *p* = 0.10); it is significant on AUC only, with average precision indistinguishable and top-decile recall slightly lower; and *p* = 0.0096 survives Bonferroni correction across that comparison's five candidates but **would not** survive correction across the approximately 50 comparisons conducted in this project. A full ablation ladder of seven attempts, six unsuccessful, is reported.

**A power bound.** With 136 spike events, a DeLong comparison has 13.5% power at a true +0.01 AUC gain and 86.5% at +0.03. The minimum detectable difference is ~0.03 AUC. Any claim of a one- or two-point improvement on a cohort of this size is indistinguishable from noise — including a naive reading of HARP's own +0.025.

---

## 8. A reporting standard

We propose six checks, implemented in the `persistence-check` package:

1. **Persistence baseline** — autocorrelated outcomes make echoing yesterday strong.
2. **Majority-class baseline** — at skewed base rates accuracy is near-meaningless.
3. **Subject-wise validation** — participant-mixing lets features act as an identity lookup.
4. **ICC of the outcome** — quantifies how much a protocol error can manufacture.
5. **Minimum detectable effect** — small cohorts cannot resolve small gains.
6. **MCC / AUC / average precision over accuracy.**

```python
from persistence_check import persistence_report, identity_leakage_check
persistence_report(df, "stress", "participant_id", "date", bins=(-0.001, 33, 66, 100))
identity_leakage_check(X, y, groups)     # gap > 0.15 AUC => severe
```

---

## 9. Limitations

- **Device class.** Both cohorts use consumer Fitbit devices, which omit electrodermal activity. Whether research-grade physiology would predict next-day affect is **formally open**. We surveyed eight candidate datasets and found none combining EDA, in-the-wild longitudinal sampling, repeated daily self-report, and sufficient participants for subject-wise validation: EDA-capable datasets are overwhelmingly laboratory or single-session, while longitudinal datasets use consumer devices. CAN-STRESS (Empatica E4, 82 participants) was fully downloaded and rejected on inspection — 77 of 83 participants have exactly one recording session, so no next-day pairs exist.
- **Task scope.** All claims concern next-day in-the-wild forecasting (task C). We make no claim about acute laboratory detection.
- **Instrument difference.** LifeSnaps measures affect as a binary item, so the replication is conceptual rather than exact.
- **Sufficiency, not attribution.** Section 6 shows the protocol *can* produce published-range results from signal-free features; it does not audit specific papers.
- **Sample size.** 31 and 49 participants. The power analysis in Section 7 is reported precisely so readers do not over-read small differences — including ours.

---

## 10. Conclusion

For next-day in-the-wild affect forecasting from consumer wearables, physiological features contribute nothing detectable and frequently degrade prediction — across two independent cohorts, two devices, two measurement instruments, seven decision thresholds, and every sensor family tested. A parameter-free persistence rule matches or beats six tuned classifiers.

The variance structure explains why: two-thirds of daily stress variance is either fixed by participant identity or captured by autocorrelation, leaving little for a sensor to claim. The same structure explains where the field's positive results come from: under participant-mixing validation, person-specific features act as an identity lookup, manufacturing up to +0.26 AUC from features containing no signal.

We do not conclude that wearables are useless for mental health. We conclude that the evidence for one specific, widely-attempted task does not currently support the claims made for it, and that the field's standard evaluation protocol is capable of producing those claims from noise. The remedy is inexpensive: report a persistence baseline, validate subject-wise, and state the minimum effect the sample can resolve.

---

## Data and code availability

Code, all result tables, and the `persistence-check` package: https://github.com/Nafis878/S.Conference

Datasets are third-party and openly available: SSAQS (10.5281/zenodo.18706837, CC-BY-4.0) and LifeSnaps (10.5281/zenodo.7229547, CC-BY-4.0). Neither is redistributed; fetch scripts are provided.

## References

1. Abd-Alrazaq A, et al. The Performance of Wearable AI in Detecting Stress Among Students: Systematic Review and Meta-Analysis. *J Med Internet Res*. 2024.
2. Saeb S, Lonini L, Jayaraman A, Mohr DC, Kording KP. The need to approximate the use-case in clinical machine learning. *GigaScience*. 2017;6(5).
3. Garcia-Ceja E, et al. A Dataset of University Students' Stress and Anxiety Levels based on Questionnaires and Wearable Sensors. *Scientific Data*. 2026.
4. Yfantidou S, et al. LifeSnaps: a 4-month multi-modal dataset capturing unobtrusive snapshots of our lives in the wild. *Scientific Data*. 2022.
5. Schmidt P, Reiss A, Duerichen R, Marberger C, Van Laerhoven K. Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection. *ICMI*. 2018.
6. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating characteristic curves. *Biometrics*. 1988;44(3):837–845.
7. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Med Decis Making*. 2006;26(6):565–574.
