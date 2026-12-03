# Single-gate XGBoost on UNSW-NB15

The experiment trains three sequentially reweighted XGBoost experts. The single gate is a multi-output Random Forest trained on 17,534 held-out rows to predict each frozen expert's binary correctness from traffic features. It picks the highest correctness score, breaking ties in favor of the earlier expert. The sequential routers train on the same rows. All four methods use the other 17,535 validation rows and the same 0.5 intrusion threshold.

| Method | Missed intrusions | False alarms | Errors | Fixed vs. baseline | New vs. baseline | Brier score | Mean experts run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | 275 | 416 | 691 | 0 | 0 | 0.027872 | 1.0000 |
| Always average all three | 264 | 403 | 667 | 95 | 71 | 0.027061 | 3.0000 |
| Sequential router | 266 | 410 | 676 | 63 | 48 | 0.027455 | 1.4448 |
| Single gate | 286 | 407 | 693 | 109 | 111 | 0.028220 | 1.0000 |

The gate selected experts one, two, and three on 14,760, 1,831, and 944 rows respectively. Its batch selection time was 0.1608 seconds including preprocessing and expert selection. This local timing excludes the chosen expert's runtime. The label-aware single-expert oracle made 452 errors.

## Run output

```text
Training expert 1/3
Training expert 2/3
Training expert 3/3
Router 1 positive targets: 6,920/17,534
Router 2 positive targets: 5,530/17,534
Gate selected expert 1: 14,760/17,535
Gate selected expert 2: 1,831/17,535
Gate selected expert 3: 944/17,535
Gate selection batch time (including preprocessing): 0.1608 s
Gate training rows: 17,534 | Evaluation rows: 17,535
Single-expert oracle errors: 452
XGBoost alone: accuracy=0.9606, precision=0.9656, recall=0.9770, F1=0.9712
Confusion matrix [[TN, FP], [FN, TP]]: [[5184, 416], [275, 11660]]
Errors: 691 | Fixed: 0 | Introduced: 0
Brier score: 0.027872 | Mean experts run: 1.0000
Always average all three: accuracy=0.9620, precision=0.9666, recall=0.9779, F1=0.9722
Confusion matrix [[TN, FP], [FN, TP]]: [[5197, 403], [264, 11671]]
Errors: 667 | Fixed: 95 | Introduced: 71
Brier score: 0.027061 | Mean experts run: 3.0000
Sequential router: accuracy=0.9614, precision=0.9661, recall=0.9777, F1=0.9718
Confusion matrix [[TN, FP], [FN, TP]]: [[5190, 410], [266, 11669]]
Errors: 676 | Fixed: 63 | Introduced: 48
Brier score: 0.027455 | Mean experts run: 1.4448
Single gate: accuracy=0.9605, precision=0.9662, recall=0.9760, F1=0.9711
Confusion matrix [[TN, FP], [FN, TP]]: [[5193, 407], [286, 11649]]
Errors: 693 | Fixed: 109 | Introduced: 111
Brier score: 0.028220 | Mean experts run: 1.0000
```
