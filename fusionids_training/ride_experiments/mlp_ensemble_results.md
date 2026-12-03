# MLP ensemble comparison on UNSW-NB15

Run on December 2, 2026 using 140,272 expert-training rows and the same 17,535 held-out validation rows as the sequential XGBoost experiment. The MLPs use the repository's 128-by-64 hidden layers, early stopping, and 50-iteration limit. The ensembles share the first MLP and use seeds 42, 43, and 44. The reweighted ensemble applies mean-normalized weights of `1 + 3 * abs(label - current_average)` to each specialist. Both weighted MLPs reached the iteration limit and emitted convergence warnings.

All ensembles use equal probability averaging and a 0.5 intrusion threshold. The final column counts rows misclassified by every individual member.

| Method | Missed intrusions | False alarms | Total errors | Brier score | All members wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single MLP | 294 | 607 | 901 | 0.034445 | 901 |
| Three independent MLPs | 349 | 529 | 878 | 0.033736 | 669 |
| Three reweighted MLPs | 389 | 501 | 890 | 0.034271 | 546 |
| Single XGBoost | 275 | 416 | 691 | 0.027872 | 691 |
| Two reweighted XGBoost experts | 261 | 406 | 667 | 0.027212 | 505 |
| Three reweighted XGBoost experts | 264 | 403 | 667 | 0.027061 | 452 |

Reweighting reduced shared MLP errors by 123 relative to independent training. The reweighted average had 12 more total errors, with 40 more missed intrusions and 28 fewer false alarms. The independent MLP ensemble improved on the single MLP by 23 total errors. Both XGBoost averages improved on the single XGBoost by 24.

## Run output

```text
Training baseline MLP (seed 42)
Training independent MLP 2 (seed 43)
Training reweighted MLP 2 (seed 43)
ConvergenceWarning: Stochastic Optimizer: Maximum iterations (50) reached and the optimization hasn't converged yet.
  warnings.warn(
Training independent MLP 3 (seed 44)
Training reweighted MLP 3 (seed 44)
ConvergenceWarning: Stochastic Optimizer: Maximum iterations (50) reached and the optimization hasn't converged yet.
  warnings.warn(
Training expert 1/3
Training expert 2/3
Training expert 3/3
Training rows: 140,272 | Evaluation rows: 17,535
Single MLP: accuracy=0.9486, precision=0.9504, recall=0.9754, F1=0.9627
Confusion matrix [[TN, FP], [FN, TP]]: [[4993, 607], [294, 11641]]
Errors: 901 | Brier score: 0.034445 | All experts wrong: 901
Three independent MLPs: accuracy=0.9499, precision=0.9563, recall=0.9708, F1=0.9635
Confusion matrix [[TN, FP], [FN, TP]]: [[5071, 529], [349, 11586]]
Errors: 878 | Brier score: 0.033736 | All experts wrong: 669
Three sequentially reweighted MLPs: accuracy=0.9492, precision=0.9584, recall=0.9674, F1=0.9629
Confusion matrix [[TN, FP], [FN, TP]]: [[5099, 501], [389, 11546]]
Errors: 890 | Brier score: 0.034271 | All experts wrong: 546
Single XGBoost: accuracy=0.9606, precision=0.9656, recall=0.9770, F1=0.9712
Confusion matrix [[TN, FP], [FN, TP]]: [[5184, 416], [275, 11660]]
Errors: 691 | Brier score: 0.027872 | All experts wrong: 691
Two sequentially reweighted XGBoost experts: accuracy=0.9620, precision=0.9664, recall=0.9781, F1=0.9722
Confusion matrix [[TN, FP], [FN, TP]]: [[5194, 406], [261, 11674]]
Errors: 667 | Brier score: 0.027212 | All experts wrong: 505
Three sequentially reweighted XGBoost experts: accuracy=0.9620, precision=0.9666, recall=0.9779, F1=0.9722
Confusion matrix [[TN, FP], [FN, TP]]: [[5197, 403], [264, 11671]]
Errors: 667 | Brier score: 0.027061 | All experts wrong: 452
```
