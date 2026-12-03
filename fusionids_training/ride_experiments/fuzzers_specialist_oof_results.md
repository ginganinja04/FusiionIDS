# UNSW-NB15 Fuzzers specialist on the audit folds

Both models used the same five stratified folds as the XGBoost error audit (seed 42). Every prediction was produced by a model trained on the other four folds. The Random Forest predicts Fuzzers versus all other flows. Both alert thresholds are 0.50. The official test split did not contribute predictions or counts.

| Metric | Count |
| --- | ---: |
| Training-partition rows scored out of fold | 175,341 |
| Actual Fuzzers | 18,184 |
| Fuzzers missed by XGBoost | 2,411 |
| Missed Fuzzers caught by the specialist | 776 |
| Other missed intrusions flagged by the specialist | 8 |
| Actual benign flows | 56,000 |
| Benign flows flagged by the specialist | 3,241 |
| New false alarms from the specialist | 758 |

| Decision rule | Missed intrusions | False alarms | Total errors |
| --- | ---: | ---: | ---: |
| XGBoost alone | 2,746 | 4,264 | 7,010 |
| Alert if either model flags the flow | 1,962 | 5,022 | 6,984 |
