"""Tune the XGBoost and reweighted Random Forest blend on validation rows."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from reweighted_xgboost import (THRESHOLD, fit_weighted_expert, intrusion_probabilities,
                               make_xgboost_pipeline)
from common import DATASETS, MODEL_ROOT, ROOT, load_dataset, report_metrics, split_training


def stacker_predictions(dataset, test_labels, baseline_scores):
    saved = pd.read_csv(ROOT / "analysis_results" / f"{dataset}_sample_details.csv")
    np.testing.assert_array_equal(saved["actual_label"], test_labels)
    np.testing.assert_allclose(saved["xgboost_probability"], baseline_scores, atol=1e-7, rtol=0)
    folder = MODEL_ROOT / dataset
    settings = json.loads((folder / "ensemble_settings.json").read_text(encoding="utf-8"))
    stacker = joblib.load(folder / "stacking_ensemble.joblib")
    if stacker["signature"] != settings["dataset_signature"]:
        raise ValueError(f"Saved stacking model and settings disagree for {dataset}")
    columns = [f"{name}_probability" for name in settings["model_order"]]
    return stacker["model"].predict(saved[columns].to_numpy())


def run_experiment(dataset: str) -> None:
    features, labels, test_features, test_labels = load_dataset(dataset)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    baseline = make_xgboost_pipeline(train_features).fit(train_features, train_labels)
    specialist = fit_weighted_expert(baseline, train_features, train_labels, "random_forest")
    xgb_validation = intrusion_probabilities(baseline, validation_features)
    rf_validation = intrusion_probabilities(specialist, validation_features)
    actual = validation_labels.to_numpy()

    # Minimize validation errors and prefer weights closest to equal on ties.
    errors = []
    for percent in range(101):
        weight = percent / 100
        scores = weight * xgb_validation + (1 - weight) * rf_validation
        errors.append(np.count_nonzero((scores >= THRESHOLD) != actual))
    selected = min(range(101), key=lambda percent: (errors[percent], abs(percent - 50), percent))
    weight = selected / 100
    print(f"RESULTS {dataset} {len(test_labels)}")
    print(f"XGBoost weight: {weight:.2f} | Random Forest weight: {1 - weight:.2f} | "
          f"Validation rows: {len(actual):,} | Tuned errors: {errors[selected]:,} | Equal errors: {errors[50]:,}")

    xgb_test = intrusion_probabilities(baseline, test_features)
    rf_test = intrusion_probabilities(specialist, test_features)
    for name, predictions in (
        ("Tuned blend", weight * xgb_test + (1 - weight) * rf_test >= THRESHOLD),
        ("Equal average", (xgb_test + rf_test) / 2 >= THRESHOLD),
        ("Original stacker", stacker_predictions(dataset, test_labels, xgb_test)),
    ):
        report_metrics(name, test_labels, predictions)
        print(f"Errors: {np.count_nonzero(predictions != test_labels.to_numpy()):,}")


if __name__ == "__main__":
    for dataset_name in DATASETS:
        run_experiment(dataset_name)
