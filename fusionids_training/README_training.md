# FusionIDS model training

Copy these scripts into the **root of your FusionIDS repository**, alongside the existing `data/` folder created by `download_fusionids_datasets_min10.py`.

## Install

Use Python 3.11 or 3.12, then install:

```bash
python -m pip install pandas numpy scikit-learn xgboost joblib
```

## Train each model

```bash
python train_mlp.py
python train_random_forest.py
python train_xgboost.py
python train_logistic_regression.py
python train_ensemble.py
```

Each script runs on all three datasets by default. To run just one dataset:

```bash
python train_random_forest.py --dataset nsl_kdd
python train_ensemble.py --dataset nsl_kdd
```

Existing saved models are **loaded automatically**. To replace a saved base model, pass `--retrain`. To retrain the stacking model, pass `--retrain` to the ensemble script. If you retrain a base model, also retrain the stacking model.

## Files

- `common.py`: reads each dataset, creates the same seeded train/validation split, and handles saved files.
- `train_model.py`: shared training code to avoid repeating logic.
- `train_mlp.py`, `train_random_forest.py`, `train_xgboost.py`, `train_logistic_regression.py`: separate model entry points.
- `train_ensemble.py`: loads the four models, compares soft and weighted voting, and trains or loads a stacking model.
- `saved_models/<dataset>/`: saved model pipelines, stacking model, and ensemble settings.

## Evaluation setup

The supplied dataset training split is divided into **80% base-model training / 20% validation**, using seed 42. The four models use the same rows for both portions. The ensemble uses validation predictions to choose weights and train stacking. The original dataset test split is reserved for evaluation. CIC uses the 175k/75k split prepared by the download script.

All models predict **benign (0)** or **intrusion (1)**. For NSL-KDD, the extra difficulty column is excluded. For UNSW-NB15, the original attack category and row ID are excluded. For CIC, flow identifiers, IP addresses, and timestamps are excluded when present.

**Important:** These are baseline configurations, not tuned models. Model files are saved with `joblib` and should only be loaded from trusted sources. Don't commit `saved_models/` or `data/` unless you intentionally want to version large binary artifacts. Add both directories to `.gitignore`.

For strict benchmarking, the stacking model should ideally be trained using out-of-fold predictions; this initial version uses one held-out validation split for simplicity. It is important not to select a final ensemble strategy by repeatedly comparing its test-set performance. Select the method using validation data, then report test performance once.
