# Original FusionIDS and reweighted pair on the test splits

The reweighted Random Forest and XGBoost were fit on the existing seeded 80% training subset. Their test probabilities were averaged equally at a 0.5 threshold. Original voting and stacking were evaluated from the saved per-flow base scores, original settings, and saved stacker. Neural-gate predictions came from the saved per-flow results. For each dataset, test labels matched the saved labels in order, and refitted XGBoost probabilities matched the saved probabilities within 1e-7. CIC-IDS2017 uses the repository's prepared test split.

## NSL-KDD (22,544 rows)

| Setup | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | 4,686 | 275 | 4,411 | 0.9684 | 0.6563 | 0.7824 |
| Original hard voting | 4,963 | 251 | 4,712 | 0.9700 | 0.6328 | 0.7660 |
| Original soft voting | 4,970 | 689 | 4,281 | 0.9254 | 0.6664 | 0.7748 |
| Original weighted voting | 4,963 | 687 | 4,276 | 0.9257 | 0.6668 | 0.7752 |
| Original stacking | 4,535 | 272 | 4,263 | 0.9692 | 0.6678 | 0.7908 |
| Original neural gate | 4,674 | 276 | 4,398 | 0.9683 | 0.6573 | 0.7830 |
| XGBoost + reweighted RF | 4,711 | 274 | 4,437 | 0.9684 | 0.6543 | 0.7809 |

## CIC-IDS2017 (75,000 rows)

| Setup | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | 78 | 51 | 27 | 0.9966 | 0.9982 | 0.9974 |
| Original hard voting | 210 | 48 | 162 | 0.9967 | 0.9890 | 0.9929 |
| Original soft voting | 120 | 54 | 66 | 0.9963 | 0.9955 | 0.9959 |
| Original weighted voting | 109 | 51 | 58 | 0.9965 | 0.9961 | 0.9963 |
| Original stacking | 85 | 41 | 44 | 0.9972 | 0.9970 | 0.9971 |
| Original neural gate | 78 | 51 | 27 | 0.9966 | 0.9982 | 0.9974 |
| XGBoost + reweighted RF | 89 | 45 | 44 | 0.9970 | 0.9970 | 0.9970 |

## UNSW-NB15 (82,332 rows)

| Setup | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | 10,680 | 9,660 | 1,020 | 0.8210 | 0.9775 | 0.8925 |
| Original hard voting | 10,884 | 9,998 | 886 | 0.8164 | 0.9805 | 0.8909 |
| Original soft voting | 12,164 | 11,573 | 591 | 0.7945 | 0.9870 | 0.8803 |
| Original weighted voting | 12,141 | 11,549 | 592 | 0.7948 | 0.9869 | 0.8805 |
| Original stacking | 10,616 | 9,688 | 928 | 0.8209 | 0.9795 | 0.8932 |
| Original neural gate | 10,666 | 9,782 | 884 | 0.8196 | 0.9805 | 0.8929 |
| XGBoost + reweighted RF | 10,617 | 9,754 | 863 | 0.8201 | 0.9810 | 0.8934 |
