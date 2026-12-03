# UNSW-NB15 Fuzzers specialist

The Random Forest predicts Fuzzers versus all other flows. Both models train on the same 140,272 rows, including 14,510 Fuzzers. Both use the standard 0.50 threshold and are evaluated on the same 17,535 held-out validation rows as earlier router experiments. The test split does not contribute to these results.

| Metric | Count |
| --- | ---: |
| Actual Fuzzers | 1,808 |
| Fuzzers missed by XGBoost | 244 |
| Missed Fuzzers caught by the specialist | 77 |
| Actual benign flows | 5,600 |
| Benign flows flagged by XGBoost | 416 |
| Benign flows flagged by the specialist | 329 |
| Benign flows flagged by the specialist alone | 75 |
| Other missed intrusions flagged by the specialist | 0 |

If either model can trigger an intrusion alert, the combined decision recovers 77 missed intrusions and adds 75 false alarms relative to XGBoost alone.
