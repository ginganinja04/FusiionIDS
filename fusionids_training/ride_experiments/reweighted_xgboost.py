"""Compare a baseline XGBoost model with an equally averaged weighted pair."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline

# Make the shared training modules available when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import DATASETS, load_dataset, make_preprocessor, report_metrics, split_training
from train_model import create_model

THRESHOLD = 0.5
ERROR_WEIGHT = 3.0


def intrusion_probabilities(model, features):
    intrusion_column = list(model.classes_).index(1)
    return model.predict_proba(features)[:, intrusion_column]


def make_xgboost_pipeline(features):
    return Pipeline([
        ("prepare", make_preprocessor(features, scale_numbers=False)),
        ("classifier", create_model("xgboost")),
    ])


def fit_weighted_expert(baseline, train_features, train_labels, second_model: str):
    # Give larger baseline errors more weight while keeping every training row.
    train_probabilities = intrusion_probabilities(baseline, train_features)
    weights = 1 + ERROR_WEIGHT * np.abs(train_labels.to_numpy() - train_probabilities)
    weights /= weights.mean()

    # Train a fresh expert with the same preprocessing and the chosen classifier.
    specialist = clone(baseline)
    specialist.set_params(classifier=create_model(second_model))
    specialist.fit(train_features, train_labels, classifier__sample_weight=weights)
    return specialist


def fit_experts(dataset: str, second_model: str):
    features, labels, _, _ = load_dataset(dataset)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    baseline = make_xgboost_pipeline(train_features)
    baseline.fit(train_features, train_labels)
    specialist = fit_weighted_expert(baseline, train_features, train_labels, second_model)
    return baseline, specialist, validation_features, validation_labels


def compare_experts(dataset: str, second_model: str = "xgboost") -> None:
    baseline, specialist, validation_features, validation_labels = fit_experts(dataset, second_model)

    # Compare both experts and their equal average on the shared validation rows.
    actual = validation_labels.to_numpy()
    baseline_probs = intrusion_probabilities(baseline, validation_features)
    specialist_probs = intrusion_probabilities(specialist, validation_features)
    average_probs = (baseline_probs + specialist_probs) / 2
    for name, probabilities in (
        ("Baseline", baseline_probs),
        ("Reweighted expert", specialist_probs),
        ("Equal average", average_probs),
    ):
        report_metrics(f"{dataset} / {name} validation", actual, probabilities >= THRESHOLD)
        print(f"Brier score: {brier_score_loss(actual, probabilities):.6f}")

    # Count errors the average fixes or introduces, including fixes it misses.
    baseline_wrong = (baseline_probs >= THRESHOLD) != actual
    specialist_correct = (specialist_probs >= THRESHOLD) == actual
    average_wrong = (average_probs >= THRESHOLD) != actual
    for label, error_name in ((1, "missed intrusions"), (0, "false alarms")):
        rows = actual == label
        fixed = rows & baseline_wrong & ~average_wrong
        introduced = rows & ~baseline_wrong & average_wrong
        fixed_by_specialist_only = rows & baseline_wrong & specialist_correct & average_wrong
        print(f"{error_name}: fixed {fixed.sum()}, introduced {introduced.sum()}, "
              f"fixed by the second expert alone {fixed_by_specialist_only.sum()}")


def main(second_model: str = "xgboost", description: str = __doc__) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", choices=DATASETS, default="nsl_kdd",
                        help="Dataset to evaluate (default: nsl_kdd)")
    arguments = parser.parse_args()
    compare_experts(arguments.dataset, second_model)


if __name__ == "__main__":
    main()
