# Reweighted XGBoost validation results

Run on November 30, 2026 using the existing seeded 80/20 training-validation split. Both experts used the baseline XGBoost configuration. The second expert used row weights of `1 + 3 * abs(label - baseline_probability)` normalized to mean one. The pair averaged probabilities equally and used a threshold of 0.5.

| Dataset | Validation rows | Baseline errors | Average errors | Fixed misses | New misses | Fixed false alarms | New false alarms | Total fixed | Total new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NSL-KDD | 25,195 | 18 | 18 | 0 | 1 | 2 | 1 | 2 | 2 |
| UNSW-NB15 | 35,069 | 1,385 | 1,333 | 103 | 68 | 89 | 72 | 192 | 140 |
| CIC-IDS2017 | 35,000 | 44 | 43 | 0 | 0 | 2 | 1 | 2 | 1 |

UNSW-NB15 had 52 fewer errors, including 35 fewer missed intrusions and 17 fewer false alarms. CIC-IDS2017 had one fewer false alarm. NSL-KDD traded one false alarm for one missed intrusion.

The detailed output counts cases where the second expert alone fixed a baseline error and the average still got it wrong.

## NSL-KDD

```text
nsl_kdd / Baseline validation: accuracy=0.9993, precision=0.9991, recall=0.9993, F1=0.9992
Confusion matrix [[TN, FP], [FN, TP]]: [[13459, 10], [8, 11718]]
Brier score: 0.000575
nsl_kdd / Reweighted expert validation: accuracy=0.9992, precision=0.9991, recall=0.9992, F1=0.9992
Confusion matrix [[TN, FP], [FN, TP]]: [[13459, 10], [9, 11717]]
Brier score: 0.000584
nsl_kdd / Equal average validation: accuracy=0.9993, precision=0.9992, recall=0.9992, F1=0.9992
Confusion matrix [[TN, FP], [FN, TP]]: [[13460, 9], [9, 11717]]
Brier score: 0.000572
missed intrusions: fixed 0, introduced 1, fixed by the second expert alone 0
false alarms: fixed 2, introduced 1, fixed by the second expert alone 0
```

## UNSW-NB15

```text
unsw_nb15 / Baseline validation: accuracy=0.9605, precision=0.9661, recall=0.9762, F1=0.9711
Confusion matrix [[TN, FP], [FN, TP]]: [[10383, 817], [568, 23301]]
Brier score: 0.027779
unsw_nb15 / Reweighted expert validation: accuracy=0.9607, precision=0.9668, recall=0.9757, F1=0.9712
Confusion matrix [[TN, FP], [FN, TP]]: [[10400, 800], [579, 23290]]
Brier score: 0.028231
unsw_nb15 / Equal average validation: accuracy=0.9620, precision=0.9669, recall=0.9777, F1=0.9722
Confusion matrix [[TN, FP], [FN, TP]]: [[10400, 800], [533, 23336]]
Brier score: 0.027087
missed intrusions: fixed 103, introduced 68, fixed by the second expert alone 86
false alarms: fixed 89, introduced 72, fixed by the second expert alone 109
```

## CIC-IDS2017

```text
cic_ids2017 / Baseline validation: accuracy=0.9987, precision=0.9958, recall=0.9978, F1=0.9968
Confusion matrix [[TN, FP], [FN, TP]]: [[28076, 29], [15, 6880]]
Brier score: 0.000991
cic_ids2017 / Reweighted expert validation: accuracy=0.9988, precision=0.9964, recall=0.9974, F1=0.9969
Confusion matrix [[TN, FP], [FN, TP]]: [[28080, 25], [18, 6877]]
Brier score: 0.001015
cic_ids2017 / Equal average validation: accuracy=0.9988, precision=0.9959, recall=0.9978, F1=0.9969
Confusion matrix [[TN, FP], [FN, TP]]: [[28077, 28], [15, 6880]]
Brier score: 0.000980
missed intrusions: fixed 0, introduced 0, fixed by the second expert alone 1
false alarms: fixed 2, introduced 1, fixed by the second expert alone 3
```
