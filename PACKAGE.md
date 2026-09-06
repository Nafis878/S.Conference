# persistence-check

Naive-baseline and identity-leakage diagnostics for wearable affect prediction.
**Run this before claiming a model works.**

## Why

Two failure modes dominate this literature, and neither is visible in an accuracy figure:

1. **No baseline.** Daily affect is autocorrelated, so "tomorrow = today" is a strong
   predictor requiring no model. Across two cohorts it matched or beat all six tuned
   classifiers. A systematic review of 19 wearable stress studies reporting pooled
   accuracy 0.856 contained **no naive baseline of any kind**.
2. **Participant-mixing validation.** Wearable features are person-specific, so under
   k-fold they act as a participant fingerprint: the model infers *who* a row belongs to
   and inherits the between-person variance. On features with **provably zero signal**
   this manufactured **+0.21 AUC**; on real features with days shuffled, **+0.27**.

## Install

```bash
pip install -e .
```

## Use

```python
from persistence_check import persistence_report, identity_leakage_check

persistence_report(df, value_col="stress", group_col="pid", time_col="date",
                   bins=(-0.001, 33, 66, 100))
identity_leakage_check(X, y, groups)      # gap > 0.15 AUC => severe
```

```bash
persistence-check data.csv --value stress --group pid --time date --bins " -0.001,33,66,100"
```

## The reporting standard

1. Persistence baseline · 2. Majority-class baseline · 3. Subject-wise validation
4. ICC of the outcome · 5. Minimum detectable effect · 6. MCC/AUC/AP over accuracy

MIT licensed.
