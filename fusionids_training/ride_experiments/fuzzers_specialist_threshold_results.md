# UNSW-NB15 Fuzzers specialist threshold tuning

For each audit evaluation fold, the next fold in rotation was reserved for threshold tuning. The tuning models fit on the other three folds. The selected cutoff maximized recovered Fuzzers within half the new false alarms of the 0.50 cutoff, breaking ties by fewer false alarms and then a lower cutoff. An infinite cutoff disables specialist alerts. The models were refitted on all four non-evaluation folds before applying the frozen cutoff. The false-alarm budget applied on the tuning fold.

| Evaluation fold | Tuning fold | Specialist cutoff | Tuning false-alarm budget |
| ---: | ---: | ---: | ---: |
| 1 | 2 | 0.5502 | 67 |
| 2 | 3 | 0.5533 | 94 |
| 3 | 4 | 0.5683 | 82 |
| 4 | 5 | 0.565 | 89 |
| 5 | 1 | 0.5545 | 82 |

Evaluation reproduced 2,411 baseline Fuzzers misses and 7,010 total errors.

| Alert rule | Fuzzers recovered | Other intrusions recovered | New false alarms | Total errors |
| --- | ---: | ---: | ---: | ---: |
| Fixed 0.50 | 776 | 8 | 758 | 6,984 |
| Tuned per fold | 473 | 2 | 365 | 6,900 |
