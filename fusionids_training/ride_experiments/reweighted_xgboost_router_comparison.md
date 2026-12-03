# Reweighted two-XGBoost router across three datasets

All methods were evaluated on the held-out half of each dataset's validation split. The Random Forest router trained on the other half. Its target is 1 when averaging the two XGBoost predictions strictly reduces squared probability error, and 0 otherwise. The intrusion threshold is 0.5.

| Dataset | Evaluation rows | XGBoost alone errors | Always averaging errors | Routed errors | Routed second-expert calls | Calls avoided vs. always averaging |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NSL-KDD | 12,598 | 7 | 7 | 8 | 4,883 (38.76%) | 7,715 |
| CIC-IDS2017 | 17,500 | 21 | 21 | 21 | 7,191 (41.09%) | 10,309 |
| UNSW-NB15 | 17,535 | 691 | 667 | 672 | 5,570 (31.77%) | 11,965 |

XGBoost alone calls the second expert on 0% of rows. Always averaging calls it on 100%. The [UNSW-NB15 run output](reweighted_xgboost_router_results.md) is saved separately.

## NSL-KDD run output

```text
Router training rows: 12,597 | Improvement targets: 4,910
XGBoost alone: accuracy=0.9994, precision=0.9993, recall=0.9995, F1=0.9994
Confusion matrix [[TN, FP], [FN, TP]]: [[6731, 4], [3, 5860]]
Brier score: 0.000522
Second expert calls: 0/12,598 (0.00%)
Errors: 7 | Fixed: 0 | Introduced: 0
Always averaging: accuracy=0.9994, precision=0.9995, recall=0.9993, F1=0.9994
Confusion matrix [[TN, FP], [FN, TP]]: [[6732, 3], [4, 5859]]
Brier score: 0.000515
Second expert calls: 12,598/12,598 (100.00%)
Errors: 7 | Fixed: 1 | Introduced: 1
Future-improvement router: accuracy=0.9994, precision=0.9993, recall=0.9993, F1=0.9993
Confusion matrix [[TN, FP], [FN, TP]]: [[6731, 4], [4, 5859]]
Brier score: 0.000529
Second expert calls: 4,883/12,598 (38.76%)
Errors: 8 | Fixed: 0 | Introduced: 1
```

## CIC-IDS2017 run output

```text
Router training rows: 17,500 | Improvement targets: 7,151
XGBoost alone: accuracy=0.9988, precision=0.9962, recall=0.9977, F1=0.9970
Confusion matrix [[TN, FP], [FN, TP]]: [[14040, 13], [8, 3439]]
Brier score: 0.000906
Second expert calls: 0/17,500 (0.00%)
Errors: 21 | Fixed: 0 | Introduced: 0
Always averaging: accuracy=0.9988, precision=0.9962, recall=0.9977, F1=0.9970
Confusion matrix [[TN, FP], [FN, TP]]: [[14040, 13], [8, 3439]]
Brier score: 0.000893
Second expert calls: 17,500/17,500 (100.00%)
Errors: 21 | Fixed: 1 | Introduced: 1
Future-improvement router: accuracy=0.9988, precision=0.9962, recall=0.9977, F1=0.9970
Confusion matrix [[TN, FP], [FN, TP]]: [[14040, 13], [8, 3439]]
Brier score: 0.000882
Second expert calls: 7,191/17,500 (41.09%)
Errors: 21 | Fixed: 0 | Introduced: 0
```
