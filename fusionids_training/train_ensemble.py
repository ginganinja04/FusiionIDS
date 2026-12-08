"""Evaluate voting and stacking using the four saved FusionIDS classifiers."""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

if __package__:
    from .common import (DATASETS, MODEL_ROOT, SEED, data_signature, load_dataset,
                         split_training, model_path, load_model, report_metrics)
else:
    from common import (DATASETS, MODEL_ROOT, SEED, data_signature, load_dataset,
                        split_training, model_path, load_model, report_metrics)

MODEL_NAMES = ("mlp", "random_forest", "xgboost", "logistic_regression")


def load_base_models(dataset: str):
    models = {}
    for name in MODEL_NAMES:
        path = model_path(dataset, name)
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run train_{name}.py --dataset {dataset} first.")
        models[name] = load_model(path, dataset, name)
    return models


def intrusion_probabilities(models, features):
    # Collect the intrusion probability from each saved model in a fixed order.
    probabilities = []
    for name in MODEL_NAMES:
        model = models[name]
        classes = model.named_steps["classifier"].classes_
        intrusion_index = list(classes).index(1)
        probabilities.append(model.predict_proba(features)[:, intrusion_index])
    return np.column_stack(probabilities)


def train_ensemble(dataset: str, retrain: bool = False):
    features, labels, test_features, test_labels = load_dataset(dataset)
    _, validation_features, _, validation_labels = split_training(features, labels)
    models = load_base_models(dataset)

    print(f"\nBuilding ensemble for {dataset}")
    validation_probabilities = intrusion_probabilities(models, validation_features)
    test_probabilities = intrusion_probabilities(models, test_features)

    for index, name in enumerate(MODEL_NAMES):
        report_metrics(f"{name} test", test_labels,
                       (test_probabilities[:, index] >= 0.5).astype(int))

    # Hard voting counts the four class decisions. Ties are resolved as benign.
    hard_votes = (test_probabilities >= 0.5).sum(axis=1)
    hard_predictions = (hard_votes > len(MODEL_NAMES) / 2).astype(int)
    report_metrics("Hard voting test", test_labels, hard_predictions)

    # Soft voting averages the four intrusion probabilities.
    soft_predictions = (test_probabilities.mean(axis=1) >= 0.5).astype(int)
    report_metrics("Soft voting test", test_labels, soft_predictions)

    # Use validation F1 to assign a fixed weight to each model.
    validation_scores = np.array([
        f1_score(validation_labels, (validation_probabilities[:, index] >= 0.5).astype(int),
                 zero_division=0)
        for index in range(len(MODEL_NAMES))
    ])
    weights = (validation_scores / validation_scores.sum()
               if validation_scores.sum() else np.full(len(MODEL_NAMES), 1 / len(MODEL_NAMES)))
    weighted_predictions = (test_probabilities @ weights >= 0.5).astype(int)
    print("Voting weights:", dict(zip(MODEL_NAMES, weights.round(4).tolist())))
    report_metrics("Weighted voting test", test_labels, weighted_predictions)

    # Stacking learns from held-out validation predictions, not training predictions.
    stack_path = MODEL_ROOT / dataset / "stacking_ensemble.joblib"
    if stack_path.exists() and not retrain:
        saved = joblib.load(stack_path)
        if saved.get("seed") != SEED or saved.get("signature") != data_signature(dataset):
            raise ValueError("Saved stacking model is outdated. Run with --retrain.")
        stacker = saved["model"]
        print(f"Loaded saved stacking model: {stack_path}")
    else:
        stacker = LogisticRegression(max_iter=500, random_state=SEED)
        stacker.fit(validation_probabilities, validation_labels)
        stack_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": stacker, "seed": SEED, "signature": data_signature(dataset)}, stack_path)
        print(f"Saved stacking model: {stack_path}")

    report_metrics("Stacking test", test_labels, stacker.predict(test_probabilities))

    # Keep the settings available for later use in the application.
    settings_path = MODEL_ROOT / dataset / "ensemble_settings.json"
    settings_path.write_text(json.dumps({"seed": SEED, "dataset_signature": data_signature(dataset),
                                         "model_order": MODEL_NAMES, "voting_weights": weights.tolist(),
                                         "classification_threshold": 0.5,
                                         "hard_voting_tie": "benign"}, indent=2), encoding="utf-8")
    print(f"Saved ensemble settings: {settings_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate hard/soft/weighted voting and stacking")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--retrain", action="store_true", help="Retrain the stacking model")
    arguments = parser.parse_args()
    datasets = DATASETS if arguments.dataset == "all" else (arguments.dataset,)
    for dataset in datasets:
        train_ensemble(dataset, arguments.retrain)


if __name__ == "__main__":
    main()
