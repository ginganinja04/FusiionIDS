"""Shared training routine used by the four individual model scripts."""
from __future__ import annotations

import argparse
import random

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from common import (DATASETS, SEED, load_dataset, split_training, make_preprocessor,
                    model_path, save_model, load_model, report_metrics)


def create_model(model_name: str):
    if model_name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=50,
                             early_stopping=True, random_state=SEED)
    if model_name == "random_forest":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
    if model_name == "xgboost":
        return XGBClassifier(n_estimators=200, max_depth=6, tree_method="hist",
                             objective="binary:logistic", eval_metric="logloss",
                             n_jobs=1, random_state=SEED)
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=500, random_state=SEED)
    raise ValueError(f"Unknown model: {model_name}")


def train_or_load(model_name: str, dataset: str, force_train: bool = False):
    random.seed(SEED)
    np.random.seed(SEED)

    features, labels, _, _ = load_dataset(dataset)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    saved_path = model_path(dataset, model_name)

    # Reuse the saved pipeline unless the user requests a fresh training run.
    if saved_path.exists() and not force_train:
        print(f"Loading existing model: {saved_path}")
        pipeline = load_model(saved_path, dataset, model_name)
    else:
        print(f"Training {model_name} on {dataset} ({len(train_features):,} samples)...")
        scale_numbers = model_name in ("mlp", "logistic_regression")
        pipeline = Pipeline([
            ("prepare", make_preprocessor(train_features, scale_numbers)),
            ("classifier", create_model(model_name)),
        ])
        pipeline.fit(train_features, train_labels)
        save_model(saved_path, pipeline, dataset, model_name)
        print(f"Saved model to: {saved_path}")

    # Report validation performance without touching the final test set.
    predictions = pipeline.predict(validation_features)
    report_metrics(f"{dataset} / {model_name} validation", validation_labels, predictions)
    return pipeline


def run_training(model_name: str):
    parser = argparse.ArgumentParser(description=f"Train or load the FusionIDS {model_name} model")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--retrain", action="store_true", help="Replace existing saved model")
    arguments = parser.parse_args()

    datasets = DATASETS if arguments.dataset == "all" else (arguments.dataset,)
    for dataset in datasets:
        print(f"\n{'=' * 65}\n{dataset}: {model_name}\n{'=' * 65}")
        train_or_load(model_name, dataset, arguments.retrain)
