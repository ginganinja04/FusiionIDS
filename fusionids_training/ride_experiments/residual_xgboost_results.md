# Residual XGBoost on UNSW-NB15

Run on November 30, 2026 with the shared seeded split of 140,272 training rows and 35,069 validation rows. The residual expert learns the true label minus the intrusion probability from a five-fold out-of-fold baseline prediction. At validation time, its full correction is added to the 200-tree baseline probability and clipped to [0, 1]. All four methods use a decision threshold of 0.5. The larger classifier has 400 trees, matching the total tree count of each two-expert setup.

| Method | Missed intrusions | False alarms | Total errors | Fixed vs. baseline | Introduced vs. baseline | F1 | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline XGBoost | 568 | 817 | 1,385 | 0 | 0 | 0.9711 | 0.027779 |
| Larger XGBoost | 554 | 776 | 1,330 | 229 | 174 | 0.9723 | 0.027184 |
| Reweighted XGBoost pair | 533 | 800 | 1,333 | 192 | 140 | 0.9722 | 0.027087 |
| Residual XGBoost pair | 603 | 810 | 1,413 | 162 | 190 | 0.9705 | 0.028650 |

The residual pair had 28 more errors than the baseline, with 35 more missed intrusions and seven fewer false alarms. The larger XGBoost had the fewest total errors. The reweighted pair had the fewest missed intrusions and the lowest Brier score.

## Run output

```text
Training rows: 140,272 | Validation rows: 35,069
Trees per expert: 200 | Larger XGBoost trees: 400
Baseline XGBoost: accuracy=0.9605, precision=0.9661, recall=0.9762, F1=0.9711
Confusion matrix [[TN, FP], [FN, TP]]: [[10383, 817], [568, 23301]]
Brier score: 0.027779
Errors: 1,385 | Fixed: 0 | Introduced: 0
Larger XGBoost: accuracy=0.9621, precision=0.9678, recall=0.9768, F1=0.9723
Confusion matrix [[TN, FP], [FN, TP]]: [[10424, 776], [554, 23315]]
Brier score: 0.027184
Errors: 1,330 | Fixed: 229 | Introduced: 174
Reweighted XGBoost pair: accuracy=0.9620, precision=0.9669, recall=0.9777, F1=0.9722
Confusion matrix [[TN, FP], [FN, TP]]: [[10400, 800], [533, 23336]]
Brier score: 0.027087
Errors: 1,333 | Fixed: 192 | Introduced: 140
Residual XGBoost pair: accuracy=0.9597, precision=0.9664, recall=0.9747, F1=0.9705
Confusion matrix [[TN, FP], [FN, TP]]: [[10390, 810], [603, 23266]]
Brier score: 0.028650
Errors: 1,413 | Fixed: 162 | Introduced: 190
```
