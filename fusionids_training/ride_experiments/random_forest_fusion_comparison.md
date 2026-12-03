# Random Forest reweighting and fusion comparison

Each configuration used the same XGBoost fit and test rows. Both Random Forests used the same training rows and hyperparameters. The reweighted forest gave more weight to rows with larger XGBoost training errors. The two logistic models fit on the same validation rows using their respective pair of scores. Equal averaging used a fixed 0.5 decision threshold. CIC-IDS2017 used the repository's prepared test split.

| Dataset | Regular RF average | Regular RF stacker | Reweighted RF average | Reweighted RF stacker |
| --- | ---: | ---: | ---: | ---: |
| NSL-KDD | 4,743 | 4,742 | 4,711 | 4,711 |
| CIC-IDS2017 | 83 | 87 | 89 | 89 |
| UNSW-NB15 | 10,703 | 10,481 | 10,617 | 10,474 |

On UNSW-NB15, stacking reduced errors by 222 with regular RF and 143 with reweighted RF. Reweighting reduced errors by 86 under equal averaging and seven under stacking. On NSL-KDD, stacking changed the total by at most one. On CIC-IDS2017, the regular RF average had the fewest errors of the four combinations.

## NSL-KDD (22,544 test rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reweighted RF stacker | 4,711 | 274 | 4,437 | 0.9684 | 0.6543 | 0.7809 |
| Regular RF stacker | 4,742 | 273 | 4,469 | 0.9684 | 0.6518 | 0.7791 |
| Reweighted RF average | 4,711 | 274 | 4,437 | 0.9684 | 0.6543 | 0.7809 |
| Regular RF average | 4,743 | 273 | 4,470 | 0.9684 | 0.6517 | 0.7791 |
| Original four-model stacker | 4,535 | 272 | 4,263 | 0.9692 | 0.6678 | 0.7908 |

## CIC-IDS2017 (75,000 test rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reweighted RF stacker | 89 | 44 | 45 | 0.9970 | 0.9970 | 0.9970 |
| Regular RF stacker | 87 | 45 | 42 | 0.9970 | 0.9972 | 0.9971 |
| Reweighted RF average | 89 | 45 | 44 | 0.9970 | 0.9970 | 0.9970 |
| Regular RF average | 83 | 46 | 37 | 0.9969 | 0.9975 | 0.9972 |
| Original four-model stacker | 85 | 41 | 44 | 0.9972 | 0.9970 | 0.9971 |

## UNSW-NB15 (82,332 test rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reweighted RF stacker | 10,474 | 9,562 | 912 | 0.8229 | 0.9799 | 0.8945 |
| Regular RF stacker | 10,481 | 9,594 | 887 | 0.8225 | 0.9804 | 0.8945 |
| Reweighted RF average | 10,617 | 9,754 | 863 | 0.8201 | 0.9810 | 0.8934 |
| Regular RF average | 10,703 | 9,887 | 816 | 0.8183 | 0.9820 | 0.8927 |
| Original four-model stacker | 10,616 | 9,688 | 928 | 0.8209 | 0.9795 | 0.8932 |
