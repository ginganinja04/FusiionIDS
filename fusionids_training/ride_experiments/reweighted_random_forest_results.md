# Reweighted Random Forest validation results

Run on November 30, 2026. The XGBoost baseline, seeded 80/20 split, row weights, equal probability average, and 0.5 decision threshold match the [two-XGBoost experiment](reweighted_xgboost_results.md). The second expert uses the repository's Random Forest configuration. All counts are from validation.

| Dataset | Second expert | Fixed misses | New misses | Fixed false alarms | New false alarms | Total fixed | Total new | Errors after averaging |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NSL-KDD | XGBoost | 0 | 1 | 2 | 1 | 2 | 2 | 18 |
| NSL-KDD | Random Forest | 0 | 0 | 1 | 1 | 1 | 1 | 18 |
| UNSW-NB15 | XGBoost | 103 | 68 | 89 | 72 | 192 | 140 | 1,333 |
| UNSW-NB15 | Random Forest | 113 | 83 | 104 | 74 | 217 | 157 | 1,325 |
| CIC-IDS2017 | XGBoost | 0 | 0 | 2 | 1 | 2 | 1 | 43 |
| CIC-IDS2017 | Random Forest | 0 | 9 | 2 | 1 | 2 | 10 | 52 |

On UNSW-NB15, the Random Forest pair had eight fewer total errors than the two-XGBoost pair, with 13 fewer false alarms and five more missed intrusions. On CIC-IDS2017 it had nine more missed intrusions and the same number of false alarms. On NSL-KDD the pairs tied on total errors.

## Random Forest experiment output

### NSL-KDD

```text
nsl_kdd / Baseline validation: accuracy=0.9993, precision=0.9991, recall=0.9993, F1=0.9992
Confusion matrix [[TN, FP], [FN, TP]]: [[13459, 10], [8, 11718]]
Brier score: 0.000575
nsl_kdd / Reweighted expert validation: accuracy=0.9991, precision=0.9995, recall=0.9986, F1=0.9991
Confusion matrix [[TN, FP], [FN, TP]]: [[13463, 6], [16, 11710]]
Brier score: 0.000934
nsl_kdd / Equal average validation: accuracy=0.9993, precision=0.9991, recall=0.9993, F1=0.9992
Confusion matrix [[TN, FP], [FN, TP]]: [[13459, 10], [8, 11718]]
Brier score: 0.000621
missed intrusions: fixed 0, introduced 0, fixed by the second expert alone 0
false alarms: fixed 1, introduced 1, fixed by the second expert alone 5
```

### UNSW-NB15

```text
unsw_nb15 / Baseline validation: accuracy=0.9605, precision=0.9661, recall=0.9762, F1=0.9711
Confusion matrix [[TN, FP], [FN, TP]]: [[10383, 817], [568, 23301]]
Brier score: 0.027779
unsw_nb15 / Reweighted expert validation: accuracy=0.9587, precision=0.9638, recall=0.9760, F1=0.9698
Confusion matrix [[TN, FP], [FN, TP]]: [[10324, 876], [573, 23296]]
Brier score: 0.029176
unsw_nb15 / Equal average validation: accuracy=0.9622, precision=0.9674, recall=0.9775, F1=0.9724
Confusion matrix [[TN, FP], [FN, TP]]: [[10413, 787], [538, 23331]]
Brier score: 0.027010
missed intrusions: fixed 113, introduced 83, fixed by the second expert alone 110
false alarms: fixed 104, introduced 74, fixed by the second expert alone 89
```

### CIC-IDS2017

```text
cic_ids2017 / Baseline validation: accuracy=0.9987, precision=0.9958, recall=0.9978, F1=0.9968
Confusion matrix [[TN, FP], [FN, TP]]: [[28076, 29], [15, 6880]]
Brier score: 0.000991
cic_ids2017 / Reweighted expert validation: accuracy=0.9981, precision=0.9961, recall=0.9945, F1=0.9953
Confusion matrix [[TN, FP], [FN, TP]]: [[28078, 27], [38, 6857]]
Brier score: 0.001679
cic_ids2017 / Equal average validation: accuracy=0.9985, precision=0.9959, recall=0.9965, F1=0.9962
Confusion matrix [[TN, FP], [FN, TP]]: [[28077, 28], [24, 6871]]
Brier score: 0.001121
missed intrusions: fixed 0, introduced 9, fixed by the second expert alone 4
false alarms: fixed 2, introduced 1, fixed by the second expert alone 8
```
