"""Stack XGBoost and reweighted Random Forest scores using validation data."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from tuned_random_forest_blend import stacker_predictions
from reweighted_xgboost import (THRESHOLD, fit_weighted_expert, intrusion_probabilities,
                               make_xgboost_pipeline)
from common import DATASETS, SEED, load_dataset, report_metrics, split_training
from train_model import create_model


def run_experiment(dataset: str) -> None:
    features, labels, test_features, test_labels = load_dataset(dataset)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    baseline = make_xgboost_pipeline(train_features).fit(train_features, train_labels)
    specialist = fit_weighted_expert(baseline, train_features, train_labels, "random_forest")

    # Fit only on scores from rows held out of both expert fits.
    validation_scores = np.column_stack((intrusion_probabilities(baseline, validation_features),
                                         intrusion_probabilities(specialist, validation_features)))
    stacker = LogisticRegression(max_iter=500, random_state=SEED)
    stacker.fit(validation_scores, validation_labels)

    # Match the Random Forest configuration and change only its training weights.
    regular_forest = clone(baseline).set_params(classifier=create_model("random_forest"))
    regular_forest.fit(train_features, train_labels)
    regular_validation_scores = np.column_stack((
        validation_scores[:, 0], intrusion_probabilities(regular_forest, validation_features),
    ))
    regular_stacker = clone(stacker).fit(regular_validation_scores, validation_labels)
    print(f"RESULTS {dataset} {len(test_labels)}")
    print(f"Stacker training rows: {len(validation_labels):,}")
    print(f"XGBoost coefficient: {stacker.coef_[0, 0]:.6f} | "
          f"Random Forest coefficient: {stacker.coef_[0, 1]:.6f} | Intercept: {stacker.intercept_[0]:.6f}")

    xgb_test = intrusion_probabilities(baseline, test_features)
    rf_test = intrusion_probabilities(specialist, test_features)
    test_scores = np.column_stack((xgb_test, rf_test))
    regular_test_scores = np.column_stack((xgb_test, intrusion_probabilities(regular_forest, test_features)))
    for name, predictions in (
        ("Two-model logistic stacker", stacker.predict(test_scores)),
        ("Regular Random Forest stacker", regular_stacker.predict(regular_test_scores)),
        ("Equal average", test_scores.mean(axis=1) >= THRESHOLD),
        ("Regular Random Forest equal average", regular_test_scores.mean(axis=1) >= THRESHOLD),
        ("Original four-model stacker", stacker_predictions(dataset, test_labels, xgb_test)),
    ):
        report_metrics(name, test_labels, predictions)
        print(f"Errors: {np.count_nonzero(predictions != test_labels.to_numpy()):,}")


if __name__ == "__main__":
    for dataset_name in DATASETS:
        run_experiment(dataset_name)
