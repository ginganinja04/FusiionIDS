# Joint blend-weight and threshold tuning

The experts were trained on the seeded 80% subset. On the remaining validation rows, the search tried XGBoost blend weights from 0 to 1 in increments of 0.01 and thresholds at distinct validation scores plus 0, 0.5, and 1. The objective was total classification errors. Weight ties favored values nearest 0.5, then thresholds nearest 0.5. XGBoost alone used the same threshold search. The selected settings were frozen before test evaluation. The original stacker retained its saved decision rule.

| Dataset | XGBoost / RF weights | Blend threshold | Blend validation errors | XGBoost threshold | XGBoost validation errors |
| --- | --- | ---: | ---: | ---: | ---: |
| NSL-KDD | 0.50 / 0.50 | 0.5794151270389557 | 14 | 0.65252882242202759 | 15 |
| CIC-IDS2017 | 0.87 / 0.13 | 0.269408198928833 | 40 | 0.35769650340080261 | 41 |
| UNSW-NB15 | 0.50 / 0.50 | 0.49856548249721527 | 1,320 | 0.47426560521125793 | 1,372 |

## NSL-KDD test (22,544 rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned blend | 4,886 | 266 | 4,620 | 0.9686 | 0.6400 | 0.7707 |
| Threshold-tuned XGBoost | 4,807 | 270 | 4,537 | 0.9685 | 0.6465 | 0.7754 |
| Original stacker | 4,535 | 272 | 4,263 | 0.9692 | 0.6678 | 0.7908 |

## CIC-IDS2017 test (75,000 rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned blend | 80 | 59 | 21 | 0.9960 | 0.9986 | 0.9973 |
| Threshold-tuned XGBoost | 76 | 53 | 23 | 0.9964 | 0.9984 | 0.9974 |
| Original stacker | 85 | 41 | 44 | 0.9972 | 0.9970 | 0.9971 |

## UNSW-NB15 test (82,332 rows)

| Method | Errors | False alarms | Missed intrusions | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned blend | 10,638 | 9,781 | 857 | 0.8197 | 0.9811 | 0.8932 |
| Threshold-tuned XGBoost | 11,013 | 10,077 | 936 | 0.8150 | 0.9794 | 0.8897 |
| Original stacker | 10,616 | 9,688 | 928 | 0.8209 | 0.9795 | 0.8932 |
