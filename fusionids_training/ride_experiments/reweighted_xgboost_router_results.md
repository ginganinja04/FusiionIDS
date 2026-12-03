# Future-improvement router for reweighted XGBoost on UNSW-NB15

The router uses traffic features and the first XGBoost model's intrusion probability. Its training target is 1 when equally averaging the two XGBoost scores strictly reduces squared probability error, and 0 otherwise. The second expert uses the same row weights as the [reweighted XGBoost experiment](reweighted_xgboost_results.md). The Random Forest router trained on 17,534 validation rows with 6,538 positive targets. All three methods used the other 17,535 validation rows and a 0.5 intrusion threshold.

| Method | Missed intrusions | False alarms | Errors | Fixed vs. baseline | New vs. baseline | Brier score | Second expert calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | 275 | 416 | 691 | 0 | 0 | 0.027872 | 0 (0.00%) |
| Always averaging | 261 | 406 | 667 | 93 | 69 | 0.027212 | 17,535 (100.00%) |
| Future-improvement router | 261 | 411 | 672 | 46 | 27 | 0.027548 | 5,570 (31.77%) |

Routing avoided 11,965 second-expert calls. Compared with always averaging, it had the same missed-intrusion count and five more false alarms. Compared with XGBoost alone, it had 19 fewer errors.

## Run output

```text
Router training rows: 17,534 | Improvement targets: 6,538
XGBoost alone: accuracy=0.9606, precision=0.9656, recall=0.9770, F1=0.9712
Confusion matrix [[TN, FP], [FN, TP]]: [[5184, 416], [275, 11660]]
Brier score: 0.027872
Second expert calls: 0/17,535 (0.00%)
Errors: 691 | Fixed: 0 | Introduced: 0
Always averaging: accuracy=0.9620, precision=0.9664, recall=0.9781, F1=0.9722
Confusion matrix [[TN, FP], [FN, TP]]: [[5194, 406], [261, 11674]]
Brier score: 0.027212
Second expert calls: 17,535/17,535 (100.00%)
Errors: 667 | Fixed: 93 | Introduced: 69
Future-improvement router: accuracy=0.9617, precision=0.9660, recall=0.9781, F1=0.9720
Confusion matrix [[TN, FP], [FN, TP]]: [[5189, 411], [261, 11674]]
Brier score: 0.027548
Second expert calls: 5,570/17,535 (31.77%)
Errors: 672 | Fixed: 46 | Introduced: 27
```
