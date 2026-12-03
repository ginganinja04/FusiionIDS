# Margin gate on UNSW-NB15

The same three sequentially reweighted XGBoost experts supply binary correctness targets for the original feature-only gate. The margin rule selects a specialist only when its predicted correctness exceeds expert 1's by more than the margin.

The seeded validation split supplied 17,534 gate-training rows, 8,767 margin-tuning rows, and 8,768 final evaluation rows. The experiment swept margins from 0.00 through 1.00 in increments of 0.01. It minimized total tuning errors, breaking ties by fewer specialist switches and then by the smaller margin. The selected margin was 0.00 with 342 tuning errors, versus 352 for XGBoost alone.

| Method | Missed intrusions | False alarms | Total errors | Fixed vs. baseline | New vs. baseline | Specialist selections | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | 122 | 217 | 339 | 0 | 0 | 0 | 0.026953 |
| Original gate | 145 | 206 | 351 | 54 | 66 | 1,394 (15.90%) | 0.028134 |
| Tuned margin gate | 145 | 206 | 351 | 54 | 66 | 1,394 (15.90%) | 0.028134 |

With a zero margin, the tuned gate made the same selections as the original gate. On final evaluation, the gate produced 11 fewer false alarms and 23 more missed intrusions than XGBoost alone.

## Run output

```text
Training expert 1/3
Training expert 2/3
Training expert 3/3
Gate training: 17,534 | Margin tuning: 8,767 | Evaluation: 8,768
Selected margin: 0.00 | Tuning errors: 342 | Switches: 1,381
Tuning errors at margin 0.00: 342 | XGBoost alone: 352
XGBoost alone: accuracy=0.9613, precision=0.9642, recall=0.9796, F1=0.9718
Confusion matrix [[TN, FP], [FN, TP]]: [[2583, 217], [122, 5846]]
Errors: 339 | Fixed: 0 | Introduced: 0
Brier score: 0.026953 | Specialist selections: 0/8,768
Original gate: accuracy=0.9600, precision=0.9658, recall=0.9757, F1=0.9707
Confusion matrix [[TN, FP], [FN, TP]]: [[2594, 206], [145, 5823]]
Errors: 351 | Fixed: 54 | Introduced: 66
Brier score: 0.028134 | Specialist selections: 1,394/8,768
Margin gate: accuracy=0.9600, precision=0.9658, recall=0.9757, F1=0.9707
Confusion matrix [[TN, FP], [FN, TP]]: [[2594, 206], [145, 5823]]
Errors: 351 | Fixed: 54 | Introduced: 66
Brier score: 0.028134 | Specialist selections: 1,394/8,768
```
