"""Compare validation-tuned blend weights and thresholds on the test splits."""
from __future__ import annotations

import numpy as np

from tuned_random_forest_blend import stacker_predictions
from reweighted_xgboost import (fit_weighted_expert, intrusion_probabilities,
                               make_xgboost_pipeline)
from common import DATASETS, load_dataset, report_metrics, split_training


def tune_threshold(scores, labels):
    order = np.argsort(scores)
    ordered_scores = scores[order]
    # At threshold t, rows below t predict benign and the rest predict intrusion.
    missed = np.r_[0, np.cumsum(labels[order])]
    thresholds = np.unique(np.r_[0.0, 0.5, 1.0, ordered_scores])
    below = np.searchsorted(ordered_scores, thresholds, side="left")
    errors = 2 * missed[below] + len(labels) - below - missed[-1]
    best = np.lexsort((thresholds, np.abs(thresholds - 0.5), errors))[0]
    return int(errors[best]), float(thresholds[best])


def run_experiment(dataset: str) -> None:
    features, labels, test_features, test_labels = load_dataset(dataset)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    baseline = make_xgboost_pipeline(train_features).fit(train_features, train_labels)
    specialist = fit_weighted_expert(baseline, train_features, train_labels, "random_forest")
    xgb_validation = intrusion_probabilities(baseline, validation_features).astype(float)
    rf_validation = intrusion_probabilities(specialist, validation_features)
    actual = validation_labels.to_numpy()
    xgb_errors, xgb_threshold = tune_threshold(xgb_validation, actual)

    candidates = []
    for percent in range(101):
        weight = percent / 100
        errors, threshold = tune_threshold(weight * xgb_validation + (1 - weight) * rf_validation, actual)
        candidates.append((errors, abs(percent - 50), abs(threshold - 0.5), percent, threshold))
    blend_errors, _, _, percent, blend_threshold = min(candidates)
    weight = percent / 100
    print(f"RESULTS {dataset} {len(test_labels)}")
    print(f"Validation rows: {len(actual):,} | XGBoost threshold: {xgb_threshold:.17g} | Errors: {xgb_errors:,}")
    print(f"Blend XGBoost weight: {weight:.2f} | Threshold: {blend_threshold:.17g} | Errors: {blend_errors:,}")

    xgb_test = intrusion_probabilities(baseline, test_features).astype(float)
    rf_test = intrusion_probabilities(specialist, test_features)
    for name, predictions in (
        ("Tuned blend", weight * xgb_test + (1 - weight) * rf_test >= blend_threshold),
        ("Threshold-tuned XGBoost", xgb_test >= xgb_threshold),
        ("Original stacker", stacker_predictions(dataset, test_labels, xgb_test)),
    ):
        report_metrics(name, test_labels, predictions)
        print(f"Errors: {np.count_nonzero(predictions != test_labels.to_numpy()):,}")


if __name__ == "__main__":
    for dataset_name in DATASETS:
        run_experiment(dataset_name)
