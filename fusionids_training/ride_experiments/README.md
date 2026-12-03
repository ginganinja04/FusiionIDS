# RIDE-inspired FusionIDS experiments

The first experiment compares the baseline XGBoost configuration, a second XGBoost trained on reweighted rows, and their equal probability average. It reports validation metrics and counts corrected errors, new errors, and cases where the second expert is right but the average is wrong.

Run from the repository root with the project dependencies installed.

```powershell
python fusionids_training/ride_experiments/reweighted_xgboost.py
```

The script defaults to NSL-KDD. Use `--dataset cic_ids2017` or `--dataset unsw_nb15` to run on the other datasets. Both experts train from scratch on the same base training split using the existing XGBoost configuration. The second expert uses `1 + 3 * abs(label - baseline_probability)` normalized to mean one. Predictions at or above `0.5` count as intrusions. The experiment evaluates on the shared validation split and keeps models in memory.

The Random Forest experiment uses the same baseline, split, weights, averaging, and diagnostics. It uses the repository's Random Forest configuration for the second expert and accepts the same dataset arguments.

```powershell
python fusionids_training/ride_experiments/reweighted_random_forest.py
```

The residual experiment runs on UNSW-NB15. It uses five stratified folds to generate out-of-fold training residuals and adds the residual expert's correction to the baseline probability. It compares all four methods on the same validation rows.

```powershell
python fusionids_training/ride_experiments/residual_xgboost.py
```

The residual router learns when that correction lowers squared probability error. It trains on one half of the validation split and compares routing, always correcting, and XGBoost alone on the other half.

```powershell
python fusionids_training/ride_experiments/residual_xgboost_router.py
```

The sequential experiment trains exactly `--k` XGBoost experts and fits a router after each expert except the last. Each new expert weights rows by the errors of the current average. The script defaults to three experts on UNSW-NB15 and accepts the other dataset names through `--dataset`.

```powershell
python fusionids_training/ride_experiments/sequential_xgboost_router.py --k 3
```

The MLP experiment compares a single network, three independently trained networks with distinct seeds, and three sequentially reweighted networks against the XGBoost baselines on the same UNSW-NB15 evaluation rows. Weighted MLP fitting requires scikit-learn 1.7 or later.

```powershell
python fusionids_training/ride_experiments/mlp_ensemble.py
```
