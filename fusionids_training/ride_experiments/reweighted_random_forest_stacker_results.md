# Two-model logistic stacker test comparison

The experts were fit on the seeded 80% training subset. A separate logistic regression for each dataset was fit on the remaining 20% validation rows using the XGBoost and reweighted Random Forest intrusion probabilities. Both the logistic stacker and equal average use the standard 0.5 decision boundary. The original FusionIDS stacker retained its saved decision rule. CIC-IDS2017 uses the repository's prepared test split.

| Dataset | Stacker training rows | XGBoost coefficient | Random Forest coefficient | Intercept |
| --- | ---: | ---: | ---: | ---: |
| NSL-KDD | 25,195 | 6.769801 | 7.292594 | -7.007655 |
| CIC-IDS2017 | 35,000 | 7.274556 | 5.985248 | -7.255109 |
| UNSW-NB15 | 35,069 | 4.747560 | 4.782848 | -4.848369 |

## NSL-KDD test (22,544 rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two-model logistic stacker | 4,711 | 274 | 4,437 | 0.9684 | 0.6543 | 0.7809 |
| Equal average | 4,711 | 274 | 4,437 | 0.9684 | 0.6543 | 0.7809 |
| Original four-model stacker | 4,535 | 272 | 4,263 | 0.9692 | 0.6678 | 0.7908 |

## CIC-IDS2017 test (75,000 rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two-model logistic stacker | 89 | 44 | 45 | 0.9970 | 0.9970 | 0.9970 |
| Equal average | 89 | 45 | 44 | 0.9970 | 0.9970 | 0.9970 |
| Original four-model stacker | 85 | 41 | 44 | 0.9972 | 0.9970 | 0.9971 |

## UNSW-NB15 test (82,332 rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two-model logistic stacker | 10,474 | 9,562 | 912 | 0.8229 | 0.9799 | 0.8945 |
| Equal average | 10,617 | 9,754 | 863 | 0.8201 | 0.9810 | 0.8934 |
| Original four-model stacker | 10,616 | 9,688 | 928 | 0.8209 | 0.9795 | 0.8932 |
