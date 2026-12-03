# Validation-tuned XGBoost and reweighted Random Forest blend

Each pair was fit on the existing 80% training subset. The XGBoost weight was swept from 0.00 to 1.00 in increments of 0.01 on the remaining 20% validation subset. Random Forest received the complementary weight. The selected blend minimized total validation errors at the 0.5 intrusion threshold. Ties favored weights closest to 0.50, then the lower XGBoost weight. The weights were frozen before test evaluation.

| Dataset | XGBoost / RF weight | Validation rows | Tuned validation errors | Equal validation errors |
| --- | --- | ---: | ---: | ---: |
| NSL-KDD | 0.34 / 0.66 | 25,195 | 16 | 18 |
| CIC-IDS2017 | 0.92 / 0.08 | 35,000 | 43 | 52 |
| UNSW-NB15 | 0.50 / 0.50 | 35,069 | 1,325 | 1,325 |

The original stacker used saved base-model probabilities. For all three datasets, the script verified that saved labels matched the test labels in order, the refitted XGBoost scores matched the saved scores within 1e-7, and the stacker signature matched its saved settings. CIC-IDS2017 uses the repository's prepared test split.

## NSL-KDD test (22,544 rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned blend | 4,736 | 271 | 4,465 | 0.9686 | 0.6521 | 0.7794 |
| Equal average | 4,711 | 274 | 4,437 | 0.9684 | 0.6543 | 0.7809 |
| Original stacker | 4,535 | 272 | 4,263 | 0.9692 | 0.6678 | 0.7908 |

## CIC-IDS2017 test (75,000 rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned blend | 77 | 50 | 27 | 0.9966 | 0.9982 | 0.9974 |
| Equal average | 89 | 45 | 44 | 0.9970 | 0.9970 | 0.9970 |
| Original stacker | 85 | 41 | 44 | 0.9972 | 0.9970 | 0.9971 |

## UNSW-NB15 test (82,332 rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned blend | 10,617 | 9,754 | 863 | 0.8201 | 0.9810 | 0.8934 |
| Equal average | 10,617 | 9,754 | 863 | 0.8201 | 0.9810 | 0.8934 |
| Original stacker | 10,616 | 9,688 | 928 | 0.8209 | 0.9795 | 0.8932 |
