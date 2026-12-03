"""Compare a sequential residual XGBoost expert with three UNSW-NB15 baselines."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBRegressor

from reweighted_xgboost import (THRESHOLD, fit_weighted_expert, intrusion_probabilities,
                               make_xgboost_pipeline)
from common import SEED, load_dataset, report_metrics, split_training

DATASET = "unsw_nb15"
FOLDS = 5


def fit_residual_pair(train_features, train_labels):
    baseline = make_xgboost_pipeline(train_features)

    # Fit preprocessing and the classifier separately in each fold so every
    # residual is based on a prediction from a model that did not see that row.
    print(f"Generating {FOLDS}-fold out-of-fold predictions")
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    out_of_fold_probs = cross_val_predict(
        baseline, train_features, train_labels, cv=folds, method="predict_proba",
    )[:, 1]
    residuals = train_labels.to_numpy() - out_of_fold_probs

    baseline.fit(train_features, train_labels)
    tree_count = baseline.named_steps["classifier"].n_estimators
    residual_expert = clone(baseline).set_params(classifier=XGBRegressor(
        n_estimators=tree_count, max_depth=6, tree_method="hist", n_jobs=1,
        objective="reg:squarederror", random_state=SEED,
    ))
    residual_expert.fit(train_features, residuals)
    return baseline, residual_expert


def corrected_probabilities(residual_expert, features, baseline_probs):
    return np.clip(baseline_probs + residual_expert.predict(features), 0.0, 1.0)


def main() -> None:
    features, labels, _, _ = load_dataset(DATASET)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    baseline, residual_expert = fit_residual_pair(train_features, train_labels)
    tree_count = baseline.named_steps["classifier"].n_estimators
    # Match the combined tree count with a single classifier trained end to end.
    larger = clone(baseline).set_params(classifier__n_estimators=2 * tree_count)
    larger.fit(train_features, train_labels)
    weighted_expert = fit_weighted_expert(baseline, train_features, train_labels, "xgboost")

    baseline_probs = intrusion_probabilities(baseline, validation_features)
    corrected_probs = corrected_probabilities(residual_expert, validation_features, baseline_probs)
    averaged_probs = (baseline_probs + intrusion_probabilities(weighted_expert, validation_features)) / 2
    actual = validation_labels.to_numpy()
    baseline_wrong = (baseline_probs >= THRESHOLD) != actual
    print(f"Training rows: {len(train_labels):,} | Validation rows: {len(actual):,}")
    print(f"Trees per expert: {tree_count} | Larger XGBoost trees: {2 * tree_count}")
    for name, probabilities in (
        ("Baseline XGBoost", baseline_probs),
        ("Larger XGBoost", intrusion_probabilities(larger, validation_features)),
        ("Reweighted XGBoost pair", averaged_probs),
        ("Residual XGBoost pair", corrected_probs),
    ):
        predictions = probabilities >= THRESHOLD
        wrong = predictions != actual
        report_metrics(name, actual, predictions)
        print(f"Brier score: {brier_score_loss(actual, probabilities):.6f}")
        print(f"Errors: {wrong.sum():,} | Fixed: {(baseline_wrong & ~wrong).sum():,} | "
              f"Introduced: {(~baseline_wrong & wrong).sum():,}")


if __name__ == "__main__":
    main()
