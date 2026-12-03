# Fixed ambiguity-band Random Forest on UNSW-NB15

The inclusive band was fixed at [0.35, 0.65] before evaluation. Five-fold stratified out-of-fold XGBoost scores selected 5,608 of 140,272 training rows for Random Forest, including 2,825 benign flows and 2,783 intrusions. A fresh XGBoost fitted on all training rows routed 661 of the 17,535 held-out validation rows (3.77%). Both fusion rules retained the baseline score outside the band and used a 0.5 intrusion threshold.

| Method | Missed intrusions | False alarms | Total errors | Errors inside band | Fixed vs. baseline | New vs. baseline | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | 275 | 416 | 691 | 269 | 0 | 0 | 0.027872 |
| Specialist only inside band | 314 | 411 | 725 | 303 | 130 | 164 | 0.028274 |
| Equal average inside band | 297 | 392 | 689 | 267 | 86 | 84 | 0.027859 |

The equal average reduced false alarms by 24 and added 22 missed intrusions. Specialist-only scoring reduced false alarms by five and added 39 missed intrusions. All changes came from the 661 routed flows.

## Run output

```text
Generating 5-fold out-of-fold XGBoost scores
Specialist training rows: 5,608/140,272 (benign: 2,825, intrusion: 2,783)
Fixed band: [0.35, 0.65]
Routed evaluation rows: 661/17,535 (3.77%)
XGBoost alone: accuracy=0.9606, precision=0.9656, recall=0.9770, F1=0.9712
Confusion matrix [[TN, FP], [FN, TP]]: [[5184, 416], [275, 11660]]
Errors: 691 | Errors inside band: 269 | Brier score: 0.027872
Missed intrusions inside band: fixed 0, introduced 0
False alarms inside band: fixed 0, introduced 0
Specialist only inside band: accuracy=0.9587, precision=0.9658, recall=0.9737, F1=0.9698
Confusion matrix [[TN, FP], [FN, TP]]: [[5189, 411], [314, 11621]]
Errors: 725 | Errors inside band: 303 | Brier score: 0.028274
Missed intrusions inside band: fixed 56, introduced 95
False alarms inside band: fixed 74, introduced 69
Equal average inside band: accuracy=0.9607, precision=0.9674, recall=0.9751, F1=0.9712
Confusion matrix [[TN, FP], [FN, TP]]: [[5208, 392], [297, 11638]]
Errors: 689 | Errors inside band: 267 | Brier score: 0.027859
Missed intrusions inside band: fixed 33, introduced 55
False alarms inside band: fixed 53, introduced 29
```
