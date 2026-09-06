# The Standard Protocol Invents the Signal It Reports

### Identity leakage, a predictability budget, and a persistence-anchored re-evaluation of wearable affect prediction across two cohorts

A published meta-analysis of wearable AI for student stress detection reports a
pooled accuracy of **0.856** across 37 estimates from 19 studies. In that same
review, the number of studies reporting **any** naive, majority-class,
persistence or chance-level baseline is **zero**, and roughly **90%** used
validation protocols that place the same participant in both training and test
data.

This project asks what happens when those two omissions are corrected — on the
SSAQS dataset (35 undergraduates, Fitbit Inspire 3, Feb–Jul 2025) and then
independently on **LifeSnaps** (71 participants, Fitbit Sense, Apr 2021–Jan 2022).
The answer, in one line:

> **On honest subject-wise evaluation, a parameter-free persistence rule
> ("tomorrow = today") matches or beats every one of six tuned classifiers, and
> adding consumer-wearable features makes prediction significantly *worse*.**

Both results are robust to the decision threshold, to sensor coverage, to the
class-definition scheme, to per-participant heterogeneity — **and both replicate
on a second cohort with a different device, a different population and a
different measurement instrument.**

---

## The four headline results

### 1. The standard benchmark is confounded by autocorrelation

Predicting tomorrow's stress *level* looks respectable and measures almost
nothing. Daily stress is autocorrelated (ρ = 0.598), so a model handed
yesterday's score scores well by echoing it.

| Level task, LOSO | Accuracy | F1 (w) | MCC |
|---|---|---|---|
| Majority class | 0.579 | 0.425 | 0.000 |
| **Persistence ("tomorrow = today")** | **0.666** | **0.667** | **0.414** |
| Best self-report model (SVM-RBF) | 0.652 | 0.654 | 0.393 |
| Best wearable model (RandomForest) | 0.510 | 0.488 | 0.080 |
| Best multimodal model (RandomForest) | 0.657 | 0.654 | 0.390 |

No model beats persistence on MCC. Any paper reporting ~0.65 accuracy on this
task without a persistence row is reporting the autocorrelation of its target.

### 2. The field reports no baselines, and its protocols inflate accuracy

**Literature audit** (`table39`, `table40`): of the 19 studies in the JMIR
meta-analysis, **0 report a naive baseline** and **17 (~90%)** used k-fold
(11/19) or a random train/test split (6/19) — protocols that let a model learn
participant identity. Saeb et al. showed record-wise validation "massively
overestimates" accuracy and is used by roughly half of wearable clinical studies.

**Measured inflation** (`table36`, `table37`, `fig32`): running the *same data,
features, models and seed* under each protocol,

| Protocol | Accuracy (RF, multimodal) | Inflation vs LOSO |
|---|---|---|
| Within-subject | 0.722 | **+5.5 pp** (MCC +0.116) |
| Random 10-fold | 0.704 | +3.8 pp |
| Random 5-fold | 0.699 | +3.2 pp |
| Random 80/20 split | 0.693 | +2.7 pp |
| **LOSO (subject-wise)** | **0.667** | — |

Inflation is positive in 15 of 16 model × protocol comparisons, but it is
**modest (2–5 points), not enough to explain 0.856 on its own**. The larger
problem is the missing baseline: 0.67 accuracy reads as a result until you see
that persistence gets 0.666.

> **Stated caveat.** Most reviewed studies perform same-moment stress
> *detection*; this work performs next-day *forecasting*, which is intrinsically
> harder. 0.856 and 0.666 are **not** directly comparable, and no claim here
> depends on comparing them.

### 3. Wearables do not merely fail to help — they significantly hurt

Holding the learner fixed and swapping self-report features for multimodal:

| Learner | Self-report | Multimodal | DeLong *p* |
|---|---|---|---|
| LogisticRegression | 0.777 | 0.707 | **< 1e-5** |
| XGBoost | 0.771 | 0.730 | 0.008 |
| LightGBM | 0.767 | 0.735 | 0.013 |

Four independent checks all point the same way:

* **Threshold sensitivity** (`table33`, `fig31`): at *every* cut point from 55 to
  80, multimodal is worse than self-report, significant at all seven
  (*p* = 0.017 → <1e-5). Wearable-only AUC stays at 0.52–0.61 throughout.
* **Feature ablation** (`table27`, `fig28`): removing **every** wearable family
  *improves* AUC (SpO2 +0.017, Fitbit stress +0.010, Activity +0.009, Sleep
  +0.008); removing self-report costs −0.055.
* **Not a missing-data artifact** (`table14`): restricting to complete-sensor
  days makes wearables *worse* (0.592 → 0.537), not better.
* **Not a hidden subgroup** (`table13`): wearables help 10 of 25 participants,
  median gain **+0.000**.
* **Clinical utility** (`table35`): multimodal is useful only over a narrow
  threshold band (pt 0.04–0.20) and has **negative net benefit above pt = 0.20** —
  i.e. acting on it would be worse than doing nothing.

### 4. What *is* predictable: transitions, not levels

Persistence is constant — and therefore has zero skill — on the three tasks a
wellbeing service would actually act on. There, the signals work:

| Task | n | Base rate | Persistence | Self-report | Wearable | Multimodal |
|---|---|---|---|---|---|---|
| **Spike onset** | 1,756 | 7.7% | 0.500 | **0.777** | 0.592 | 0.768 |
| **Direction of change** | 2,053 | 46.8% | 0.500 | **0.731** | 0.531 | 0.714 |
| **Recovery from high** | 297 | 45.1% | 0.500 | 0.749 | 0.627 | **0.765** |

Flagging the highest-risk **10% of student-days captures 37.5% of all spikes —
3.74× better than random**. All three tasks were pre-specified in
`src/clinical_tasks.py` before being run, and all three are reported.


### 5. Both findings replicate on an independent cohort

LifeSnaps (Yfantidou et al. 2022; 71 participants, Fitbit Sense, daily SEMA) is
an independent test. Its affect measure is a **binary** item (TENSE/ANXIOUS,
21.9% positive) rather than a 0–100 scale, so the three-class level task cannot
transfer and the binary next-day question is used instead. A claim surviving a
change of cohort *and* of instrument is the stronger claim.

| | SSAQS | LifeSnaps |
|---|---|---|
| Participants / pairs | 31 / 2,053 | 49 / 1,992 |
| Device | Fitbit Inspire 3 | Fitbit Sense |
| Target | stress 0–100 (3-class) | TENSE/ANXIOUS (binary) |
| **Wearable-only AUC** | **0.555** | **0.487** |
| Self-report AUC | 0.787 | 0.700 |
| Multimodal AUC | 0.793 | 0.673 |
| Wearables degrade? | yes, all 7 thresholds | yes, 2/2 learners |

* **Wearable-only prediction is at or below chance on both cohorts** — LifeSnaps
  AUC 0.487 (LR) and 0.440 (RF), MCC 0.014 and 0.000. Worse than in SSAQS.
* **Adding wearables degrades AUC** in both learners on LifeSnaps
  (LR −0.027, *p* = 0.0011; RF −0.014, *p* = 0.161 — same direction, significant
  in one).
* **Persistence still beats tuned models on MCC** (0.240 vs 0.224), replicating
  C1 — **but not on AUC** (0.620 vs 0.700), where the models rank better. Stated
  precisely in `table43`: C1 replicates on MCC and does *not* on ranking.
* **Accuracy is confirmed near-useless here**: the LifeSnaps majority baseline is
  0.781 and the best model reaches 0.792 — a gain of 1.1 points that would look
  impressive reported alone.

Full verdict in `table43_replication_verdict`, cohort comparison in `table44`.


### 6. Why wearables cannot help, and where the field's numbers come from

The results above show *that* wearables fail. This section shows *why*, and
demonstrates the mechanism that produces the literature's positive findings.

**The predictability budget** (`table49`, `fig33`). Decomposing daily stress
variance into its sources bounds what any sensor could contribute:

| Component | Share | Reachable under LOSO? | Under k-fold? |
|---|---|---|---|
| Between-person (who the participant is) | **33.3%** | No — a held-out participant's mean is unknown | **Yes** |
| Within-person autocorrelation (persistence) | 10.4% | Yes — needs no model | Yes |
| Unexplained day-to-day variation | **56.3%** | *The only share available to a wearable* | Same |

**The identity-leakage mechanism** (`table54`). The between-person share is large
and, crucially, *reachable under participant-mixing validation*. Wearable features
are strongly person-specific — resting heart rate, habitual step count, sleep
duration — so they function as a **participant fingerprint**. A model can infer
*which person this is* and inherit the between-person variance without any
relationship to daily stress whatsoever.

Demonstrated directly, with features whose **true AUC is 0.500 by construction**:

| Feature set | True AUC | k-fold AUC | LOSO AUC | Spurious gain |
|---|---|---|---|---|
| Synthetic, participant identity only | 0.500 | **0.722** | 0.515 | **+0.207** |
| Real wearables, days shuffled within participant | 0.500 | **0.772** | 0.595 | **+0.272** |

The second row is the important one. Real wearable features, with every genuine
day-to-day relationship destroyed by shuffling, still yield **AUC 0.772** under
the field's standard protocol — *higher than the honest AUC of the best real model
in this study* (0.777 self-report, subject-wise). Reported accuracy was 0.865,
against a majority baseline of 0.855 and an MCC of 0.27.

This is a sufficient explanation for how a literature with no baselines and ~90%
participant-mixing validation arrives at a pooled accuracy of 0.856. It does not
prove any particular published result is spurious — that would require re-running
each study — but it establishes that the protocol alone can produce results in
exactly that range from features containing no signal.

**The Persistence-Anchored Reporting Standard** (`table55`), six checks any paper
in this area should report, implemented as a reusable diagnostic in
`src/predictability.py::persistence_report`:

1. Persistence baseline · 2. Majority-class baseline · 3. Subject-wise validation
· 4. ICC of the outcome · 5. Minimum detectable effect · 6. MCC/AUC/AP over accuracy

```python
from predictability import persistence_report
report, budget = persistence_report(df, "stress", "participant_id", "date",
                                    bins=(-0.001, 33, 66, 100))
```

Runs on any (participant, time, outcome) series and returns the baselines, ICC,
autocorrelation, predictability budget and minimum detectable effect — the numbers
a reader needs before believing a reported accuracy.

### Scope: consumer wearables, and why a third cohort was not possible

The strongest objection to a Fitbit-only null is that consumer wrist devices omit
**electrodermal activity**, the canonical autonomic stress signal. A third cohort
using an EDA-capable device was therefore attempted. It was not achievable, and
the reason is itself informative (`table46`, `table47`).

Requirements: (a) EDA-capable device, (b) in-the-wild longitudinal ≥2 weeks,
(c) repeated daily self-report, (d) ≥20 participants for subject-wise CV.

| Dataset | Device | EDA | Design | Verdict |
|---|---|---|---|---|
| CAN-STRESS | Empatica E4 | ✓ | in-the-wild sessions | **rejected**: 1 session per participant (77/83) — no next-day pairs |
| ADARP | Empatica E4 | ✓ | 14 days, EMA 4×/day | **rejected**: ~11 participants; EMA file is an unstructured codebook |
| K-EmoPhone | MS Band 2 | ✓ | 7 days, 77 students | **unavailable**: Zenodo access restricted |
| ISPAAD / QoL_Stress / WESAD | E4, ECG | ✓ | laboratory protocols | **rejected**: single session, no next-day structure |

CAN-STRESS was fully downloaded (1.2 GB) and integrity-verified before rejection;
its `A01xxxx` archive prefixes turned out to be Empatica **device serials** shared
across participants, not participant identifiers.

**The structural gap:** datasets carrying EDA are overwhelmingly laboratory or
single-session, while datasets longitudinal enough to study day-to-day affect use
consumer devices that omit EDA. None of the eight surveyed combined both.

**Consequence for scope.** These findings are established for **consumer wrist
wearables across two independent cohorts**. Whether research-grade physiology
(EDA) would predict next-day affect in the wild is **formally open and not
answerable with currently available open data** — a gap future data collection
should close (≥4 weeks of daily self-report, ≥30 participants, EDA-capable device).

---

## Secondary: a personalised model (HARP-E)

Reported as a secondary contribution, because its evidence is much weaker than
the results above and it should not carry the paper.

`src/harp.py` implements HARP. The design follows from the diagnosis: persistence
wins because it is perfectly personalised, but it assumes an autoregressive
coefficient of 1.0, whereas the measured per-participant coefficient has median
0.395 with **all 31 participants below 0.9**. HARP replaces that with an
empirical-Bayes personal anchor and, for threshold tasks, standardises the
distance to the cut point by each participant's own predictive scale.

| Model | Pooled AUC | AP | vs best single |
|---|---|---|---|
| LogisticRegression \| self-report | 0.7772 | 0.2810 | reference |
| Geometry (0 fitted parameters) | 0.7822 | 0.2292 | +0.005 (*p* = 0.78) |
| **HARP-E** | **0.8022** | 0.2833 | **+0.0250 (*p* = 0.0096)** |

**Why this is secondary, stated plainly:**

* The gain is **between-person, not within-person**. Per-participant AUC is
  *worse* (0.649 vs 0.668; 7/25 improve, *p* = 0.10). HARP-E suits cohort triage,
  not individual longitudinal monitoring (`fig30`).
* Significant on AUC only. Average precision is indistinguishable (+0.002,
  CI [−0.021, +0.027]) and top-decile recall is slightly *lower* (0.346 vs 0.375).
* *p* = 0.0096 survives Bonferroni across that comparison's five candidates but
  **would not survive correction across the ~50 comparisons run in this project**.
* The full ladder of **seven attempts, six of which lost**, is in `table24` —
  including three defeats that turned out to be bugs in my own code.

### The honest power bound (`table23`)

With 136 spike events, a DeLong comparison has 13.5% power at a true +0.01 AUC
gain and 86.5% at +0.03. **The minimum detectable difference is ~0.03 AUC.** Any
claim of a one- or two-point improvement on a cohort this size — including a
naive reading of HARP-E's +0.025 — is indistinguishable from noise. This bound is
the most transferable thing the modelling exercise produced.

---

## Scope: a task taxonomy

The literature pools tasks of very different difficulty under "stress detection".
We distinguish three, and **every claim here is scoped to task C**.

| | Task | True effect | Protocol-inflation risk | This work |
|---|---|---|---|---|
| **A** | Acute laboratory detection (induced stressor) | Large | Low | does **not** apply |
| **B** | Same-moment in-the-wild detection | Small–moderate | Moderate | partially |
| **C** | **Next-day in-the-wild forecasting** | Near zero for wearables | **Severe** | **all claims** |

This is not rhetorical. WESAD — the canonical task-A benchmark — reports ~93%
under *both* subject-wise and 10-fold validation. That is not a counterexample to
our argument but a **prediction** of it, which we verify by simulation
(`table58`, `fig34`; ICC fixed at the measured 0.319):

| True effect (SD) | 10-fold | LOSO | Inflation | % spurious |
|---|---|---|---|---|
| **0.00** | 0.580 | 0.472 | **+0.108** | **135%** |
| 0.20 | 0.649 | 0.568 | +0.081 | 54% |
| 0.50 | 0.823 | 0.777 | +0.046 | 14% |
| **1.00** | 0.967 | 0.952 | **+0.014** | **3%** |
| ≥2.00 | 1.000 | 1.000 | 0.000 | 0% |

**Protocol error is harmless where the effect is strong and fatal where it is
weak.** A meta-analysis pooling both inherits the artifact from its weakest
studies while appearing corroborated by its strongest. We make no claim that
wearables fail at acute laboratory detection — the evidence is that they succeed.

---

## Dataset

Garcia-Ceja, E., Alvarado-Uribe, J., Escamilla-Ambrosio, P. J., Lara, A.,
Mena-Martinez, A., Gallegos-Garcia, G., Gonzalez-Mendoza, M., Monroy, R.,
Martinez Luna, G., & Fernández-Cárdenas, J. M. (2026). *A Dataset of University
Students' Stress and Anxiety Levels based on Questionnaires and Wearable
Sensors.* **Scientific Data**. https://doi.org/10.1038/s41597-026-07085-7 ·
Data: https://doi.org/10.5281/zenodo.18706837 (CC-BY-4.0)

35 undergraduates at two Mexican universities, February–July 2025. Daily stress
and anxiety self-reports (0–100) plus Fitbit Inspire 3 streams: HRV, sleep, SpO2,
stress score, activity level, steps. 32 have Fitbit data; 3 contributed
questionnaires only.

**External validation** against LifeSnaps (Yfantidou et al., 71 participants,
4 months, Fitbit Sense; https://doi.org/10.5281/zenodo.7229547) is set up in
`src/lifesnaps_loader.py` — see *External validation* below for status.

---

## Quick start

```bash
pip install -r requirements.txt
python download_data.py                                 # fetch SSAQS from Zenodo
python main.py --task classification --experiment all   # full pipeline (~18 min)
```

| Script | What it adds |
|---|---|
| `main.py` | Full pipeline: 3 experiments × 6 models, SHAP, statistics, clinical tasks |
| `run_tasks.py` | Task suite, both SMOTE settings, coverage + heterogeneity checks |
| `run_ablation.py` | 23-configuration breakdown, correlation structure, stacked ensemble |
| `run_clinical_utility.py` | Threshold sensitivity + decision-curve analysis |
| `run_protocol_audit.py` | Protocol-inflation experiment (LOSO vs k-fold vs within-subject) |
| `run_harp.py` | HARP ablation ladder on the level task |
| `run_lifesnaps.py` | External validation on the LifeSnaps cohort |
| `run_novelty.py` | Predictability budget, identity-leakage demo, reporting standard |
| `run_taxonomy.py` | Task taxonomy and the inflation-vs-effect-size simulation |

CLI flags for `main.py`: `--task {classification,regression}`,
`--experiment {self_report,wearable,multimodal,all}`,
`--target-scheme {absolute,personalized}`, `--horizon N`, `--no-smote`,
`--fast`, `--skip-secondary`, `--skip-tasks`, `--output_dir`.

---

## Five decisions that shape the results

**1. The target is *next-day* stress, not same-day.** Self-report features
include day-*t* stress, which *is* the day-*t* label; with a same-day target
Experiment 1 becomes an identity mapping and scores ~100%. Only calendar-adjacent
`(t, t+1)` pairs are used: **2,754 of 3,132** participant-days. A leakage guard
asserts no feature correlates > 0.95 with the target (highest observed: 0.618).

**2. Timezones are resolved per stream, not assumed.** `activity_level`,
`oxygen`, `sleep` and `steps` carry a `Z` suffix and are true UTC; `hrv.csv` is
naive **local** time. Verified from diurnal profiles: after a −6 h shift, steps
bottom out at 01:00–04:00 local and SpO2 sampling peaks at 00:00–05:00 (Fitbit
samples SpO2 during sleep), while raw HRV already clusters 22:00–08:00. Ignoring
this misassigns ~25% of each day's sensor data to the wrong calendar day.

**3. SpO2 is filtered to 70–100%, not 95–100%.** Exactly `50.0` is a Fitbit
failure sentinel (19.3% of 978k readings). A 95–100 window would discard **71%**
of readings — the cohort median is 92.4%.

**4. All experiments are scored on identical rows.** Coverage is uneven (74%
steps, 54% HRV, 50% sleep, 40% Fitbit stress). One common cohort is fixed first —
**2,053 participant-days from 31 participants** — then gaps are imputed within
participant with per-family missingness indicators.

**5. Two target definitions are reported.** Mean stress ranges **12.1 to 89.2**
across students. Absolute cut points are the headline; within-participant
tertiles run as a sensitivity analysis.

---

## Methodology

**Evaluation.** Leave-One-Subject-Out is primary. Because many LOSO folds contain
only one or two classes, headline metrics come from **pooled out-of-fold
predictions**; per-fold accuracy is the paired sample for significance tests.

**Leakage control.** Scaling and SMOTE live inside the CV pipeline. Rolling
features are right-closed at day *t*; within-participant normalisation uses
*expanding* (past-only) statistics.

**Models.** Logistic Regression, Random Forest, XGBoost, SVM-RBF, LightGBM, MLP.
Seed 42 throughout.

**Statistics.** Friedman + Nemenyi across models; Wilcoxon signed-rank for paired
comparisons; **DeLong** for correlated AUCs (validated against sklearn to 6
decimals); bootstrap CIs for average precision; simulation-based power analysis.

---

## External validation

**Completed.** `run_lifesnaps.py` replicates both central claims on LifeSnaps
(49 usable participants, 1,992 next-day pairs). Results in `table41`, DeLong
degradation tests in `table42`, the per-claim verdict in `table43`, and the
two-cohort comparison in `table44`.

Two schema hazards are handled explicitly in `src/lifesnaps_loader.py`, since
either would have produced a confident false result: LifeSnaps' `stress_score`
column is Fitbit's **device-computed** score, not a self-report (a generic
"find the stress column" heuristic selects it and silently moves a wearable
signal into the self-report arm), and the SEMA affect items are binary rather
than continuous.

---

## Outputs

**41+ tables**, **32+ figures** (300-DPI PNG + vector PDF) in `outputs/`.
Key ones: `table3` all models × experiments · `table9` naive baselines ·
`table11` clinical tasks · `table23` power analysis · `table24` HARP ablation
ladder · `table25` 23-configuration breakdown · `table27` feature-family ablation
· `table33` threshold sensitivity · `table34` decision curves · `table36`
protocol inflation · `table39` literature audit.

Figure conventions: modality/experiment identity uses a fixed-order categorical
palette validated colourblind-safe (worst adjacent pair ΔE 28.2 protanopia,
22.6 tritanopia in OKLab×100); stress class is ordered so it uses a single-hue
sequential ramp; correlations use a diverging map with a neutral midpoint. Every
multi-series figure carries a legend and direct value labels. No dual y-axes.

---


---

## The `persistence-check` package

The reporting standard is shipped as an installable diagnostic so it can be
adopted rather than merely recommended:

```bash
pip install -e .
```
```python
from persistence_check import persistence_report, identity_leakage_check
persistence_report(df, "stress", "participant_id", "date", bins=(-0.001, 33, 66, 100))
identity_leakage_check(X, y, groups)      # gap > 0.15 AUC => severe
```
```bash
persistence-check data.csv --value stress --group pid --time date
```

Validated against this study's own results: on the real SSAQS wearable features
`identity_leakage_check` returns **AUC 0.824 (k-fold) vs 0.568 (LOSO), gap
+0.256, verdict SEVERE**.

## Manuscript

The full paper is in [`MANUSCRIPT.md`](MANUSCRIPT.md).

## Reproducibility

Seed 42 across Python, NumPy and every model. Out-of-fold predictions are cached
to `outputs/models/*.npz` so every statistical test can be recomputed without
refitting. Intermediate `merged_dataset.csv` and `features.csv` are written so
any stage can be re-run independently.

## License

Pipeline code: MIT. SSAQS and LifeSnaps are CC-BY-4.0 and must be cited
separately.
