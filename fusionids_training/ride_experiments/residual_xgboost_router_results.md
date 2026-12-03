# Future-improvement router for residual XGBoost on UNSW-NB15

Run on November 30, 2026. The residual expert uses the same five-fold out-of-fold training procedure as the [residual XGBoost experiment](residual_xgboost_results.md). The router uses traffic features and the baseline XGBoost probability. Its training target is 1 if adding the full correction and clipping to [0, 1] strictly reduces that row's squared probability error, and 0 otherwise. The Random Forest router trained on 17,534 validation rows, of which 11,073 had an improvement target. All methods were scored on the other 17,535 validation rows at a decision threshold of 0.5.

| Method | Missed intrusions | False alarms | Errors | Fixed vs. baseline | New vs. baseline | Brier score | Residual expert calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | 275 | 416 | 691 | 0 | 0 | 0.027872 | 0 (0.00%) |
| Always apply correction | 297 | 407 | 704 | 73 | 86 | 0.028716 | 17,535 (100.00%) |
| Future-improvement router | 286 | 413 | 699 | 43 | 51 | 0.028217 | 11,045 (62.99%) |

Routing saved 6,490 residual expert calls and made five fewer errors than always applying the correction. Relative to XGBoost alone, routing produced three fewer false alarms and eleven more missed intrusions.

## Run output

```text
Router training rows: 17,534 | Improvement targets: 11,073
XGBoost alone: accuracy=0.9606, precision=0.9656, recall=0.9770, F1=0.9712
Confusion matrix [[TN, FP], [FN, TP]]: [[5184, 416], [275, 11660]]
Brier score: 0.027872
Second expert calls: 0/17,535 (0.00%)
Errors: 691 | Fixed: 0 | Introduced: 0
Always applying the correction: accuracy=0.9599, precision=0.9662, recall=0.9751, F1=0.9706
Confusion matrix [[TN, FP], [FN, TP]]: [[5193, 407], [297, 11638]]
Brier score: 0.028716
Second expert calls: 17,535/17,535 (100.00%)
Errors: 704 | Fixed: 73 | Introduced: 86
Future-improvement router: accuracy=0.9601, precision=0.9658, recall=0.9760, F1=0.9709
Confusion matrix [[TN, FP], [FN, TP]]: [[5187, 413], [286, 11649]]
Brier score: 0.028217
Second expert calls: 11,045/17,535 (62.99%)
Errors: 699 | Fixed: 43 | Introduced: 51
```
