# Future-improvement router on UNSW-NB15

The first expert is the baseline XGBoost model. The second is the reweighted Random Forest from the mixed-expert experiment. Both experts are frozen before training the router.

The router uses traffic features and the XGBoost probability. Its training target is 1 when the equal average has strictly lower squared probability error than XGBoost alone, and 0 otherwise. The validation split was divided into 17,534 router-training rows and 17,535 evaluation rows. Of the router-training rows, 14,245 (81.24%) had a positive target.

| Method | False alarms | Missed intrusions | Total errors | Fixed | Introduced | Brier score | Second expert calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | 416 | 275 | 691 | 0 | 0 | 0.027872 | 0 (0.00%) |
| Always averaging | 401 | 258 | 659 | 110 | 78 | 0.026997 | 17,535 (100.00%) |
| Future-improvement router | 406 | 266 | 672 | 52 | 33 | 0.027231 | 14,081 (80.30%) |

The router avoided 3,454 second-expert calls compared with always averaging. It made 19 fewer errors than XGBoost alone and 13 more than always averaging.

## Run output

```text
Router training rows: 17,534 | Improvement targets: 14,245
XGBoost alone: accuracy=0.9606, precision=0.9656, recall=0.9770, F1=0.9712
Confusion matrix [[TN, FP], [FN, TP]]: [[5184, 416], [275, 11660]]
Brier score: 0.027872
Second expert calls: 0/17,535 (0.00%)
Errors: 691 | Fixed: 0 | Introduced: 0
Always averaging: accuracy=0.9624, precision=0.9668, recall=0.9784, F1=0.9726
Confusion matrix [[TN, FP], [FN, TP]]: [[5199, 401], [258, 11677]]
Brier score: 0.026997
Second expert calls: 17,535/17,535 (100.00%)
Errors: 659 | Fixed: 110 | Introduced: 78
Future-improvement router: accuracy=0.9617, precision=0.9664, recall=0.9777, F1=0.9720
Confusion matrix [[TN, FP], [FN, TP]]: [[5194, 406], [266, 11669]]
Brier score: 0.027231
Second expert calls: 14,081/17,535 (80.30%)
Errors: 672 | Fixed: 52 | Introduced: 33
```
