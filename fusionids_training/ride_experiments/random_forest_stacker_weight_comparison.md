# Regular versus reweighted Random Forest in the two-model stacker

Each comparison uses the same XGBoost fit, Random Forest configuration, and seeded data split. The reweighted forest gives larger weights to rows with larger XGBoost training errors. Both logistic stackers train separately on their respective two scores from the same validation rows. Test predictions use the standard 0.5 decision boundary. CIC-IDS2017 uses the repository's prepared test split.

## NSL-KDD (22,544 test rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reweighted Random Forest stacker | 4,711 | 274 | 4,437 | 0.9684 | 0.6543 | 0.7809 |
| Regular Random Forest stacker | 4,742 | 273 | 4,469 | 0.9684 | 0.6518 | 0.7791 |
| Equal average with reweighted Random Forest | 4,711 | 274 | 4,437 | 0.9684 | 0.6543 | 0.7809 |
| Original four-model stacker | 4,535 | 272 | 4,263 | 0.9692 | 0.6678 | 0.7908 |

## CIC-IDS2017 (75,000 test rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reweighted Random Forest stacker | 89 | 44 | 45 | 0.9970 | 0.9970 | 0.9970 |
| Regular Random Forest stacker | 87 | 45 | 42 | 0.9970 | 0.9972 | 0.9971 |
| Equal average with reweighted Random Forest | 89 | 45 | 44 | 0.9970 | 0.9970 | 0.9970 |
| Original four-model stacker | 85 | 41 | 44 | 0.9972 | 0.9970 | 0.9971 |

## UNSW-NB15 (82,332 test rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reweighted Random Forest stacker | 10,474 | 9,562 | 912 | 0.8229 | 0.9799 | 0.8945 |
| Regular Random Forest stacker | 10,481 | 9,594 | 887 | 0.8225 | 0.9804 | 0.8945 |
| Equal average with reweighted Random Forest | 10,617 | 9,754 | 863 | 0.8201 | 0.9810 | 0.8934 |
| Original four-model stacker | 10,616 | 9,688 | 928 | 0.8209 | 0.9795 | 0.8932 |
