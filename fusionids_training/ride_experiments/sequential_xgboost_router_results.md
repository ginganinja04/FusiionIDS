# Sequential reweighted XGBoost with three experts on UNSW-NB15

The first expert trains on unweighted rows. Each later expert uses mean-normalized weights of `1 + 3 * abs(label - current_average)`. The experts are frozen before fitting the two Random Forest routers. Each router sees the traffic features and the expert scores available at that stage. Its target is 1 if any later cumulative average strictly lowers squared probability error. Routers trained on 17,534 validation rows. All four methods were evaluated on the other 17,535 rows with an intrusion threshold of 0.5.

| Method | Missed intrusions | False alarms | Total errors | Brier score | Mean experts run |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | 275 | 416 | 691 | 0.027872 | 1.0000 |
| Always average first two | 261 | 406 | 667 | 0.027212 | 2.0000 |
| Always average all three | 264 | 403 | 667 | 0.027061 | 3.0000 |
| Routed three-expert ensemble | 266 | 410 | 676 | 0.027455 | 1.4448 |

Routing reached expert two on 6,228 rows (35.52%) and expert three on 1,572 rows (8.96%). It saved 27,270 expert calls (51.84%) compared with always running all three experts and made nine more errors.

## Run output

```text
Training expert 1/3
Training expert 2/3
Training expert 3/3
Router 1 positive targets: 6,920/17,534
Router 2 positive targets: 5,530/17,534
Router training rows: 17,534 | Evaluation rows: 17,535
First 1 expert(s): accuracy=0.9606, precision=0.9656, recall=0.9770, F1=0.9712
Confusion matrix [[TN, FP], [FN, TP]]: [[5184, 416], [275, 11660]]
Errors: 691 | Brier score: 0.027872 | Mean experts run: 1.0000
First 2 expert(s): accuracy=0.9620, precision=0.9664, recall=0.9781, F1=0.9722
Confusion matrix [[TN, FP], [FN, TP]]: [[5194, 406], [261, 11674]]
Errors: 667 | Brier score: 0.027212 | Mean experts run: 2.0000
First 3 expert(s): accuracy=0.9620, precision=0.9666, recall=0.9779, F1=0.9722
Confusion matrix [[TN, FP], [FN, TP]]: [[5197, 403], [264, 11671]]
Errors: 667 | Brier score: 0.027061 | Mean experts run: 3.0000
Routed: accuracy=0.9614, precision=0.9661, recall=0.9777, F1=0.9718
Confusion matrix [[TN, FP], [FN, TP]]: [[5190, 410], [266, 11669]]
Errors: 676 | Brier score: 0.027455 | Mean experts run: 1.4448
Routed rows stopping after expert 1: 11,307
Routed rows stopping after expert 2: 4,656
Routed rows stopping after expert 3: 1,572
```
