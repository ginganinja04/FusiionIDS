"""Compare independent and sequentially reweighted MLPs with XGBoost on UNSW-NB15."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from reweighted_xgboost import ERROR_WEIGHT, THRESHOLD, intrusion_probabilities
from sequential_xgboost_router import fit_sequential_experts
from common import SEED, load_dataset, make_preprocessor, report_metrics, split_training
from train_model import create_model

DATASET = "unsw_nb15"
EXPERT_COUNT = 3


def fit_mlp(features, labels, seed, weights=None):
    model = Pipeline([
        ("prepare", make_preprocessor(features, scale_numbers=True)),
        ("classifier", create_model("mlp").set_params(random_state=seed)),
    ])
    if weights is None:
        return model.fit(features, labels)
    return model.fit(features, labels, classifier__sample_weight=weights)


def fit_mlp_ensembles(features, labels):
    # Share expert one and use matching seeds for both MLP ensembles.
    print(f"Training baseline MLP (seed {SEED})")
    baseline = fit_mlp(features, labels, SEED)
    independent = [baseline]
    sequential = [baseline]
    total = intrusion_probabilities(baseline, features).astype(float)
    actual = labels.to_numpy()
    for index in range(1, EXPERT_COUNT):
        seed = SEED + index
        print(f"Training independent MLP {index + 1} (seed {seed})")
        independent.append(fit_mlp(features, labels, seed))
        print(f"Training reweighted MLP {index + 1} (seed {seed})")
        weights = 1 + ERROR_WEIGHT * np.abs(actual - total / index)
        expert = fit_mlp(features, labels, seed, weights / weights.mean())
        sequential.append(expert)
        if index + 1 < EXPERT_COUNT:
            total += intrusion_probabilities(expert, features)
    return independent, sequential


def report_ensemble(name, probabilities, actual):
    average = probabilities.mean(axis=1, dtype=float)
    wrong = (probabilities >= THRESHOLD) != actual[:, None]
    report_metrics(name, actual, average >= THRESHOLD)
    print(f"Errors: {np.count_nonzero((average >= THRESHOLD) != actual):,} | "
          f"Brier score: {brier_score_loss(actual, average):.6f} | "
          f"All experts wrong: {np.count_nonzero(wrong.all(axis=1)):,}")


def main() -> None:
    features, labels, _, _ = load_dataset(DATASET)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    # Match the evaluation half used by the sequential XGBoost experiment.
    _, evaluation_features, _, evaluation_labels = train_test_split(
        validation_features, validation_labels, test_size=0.5, random_state=SEED, stratify=validation_labels,
    )
    with threadpool_limits(limits=2, user_api="blas"):
        independent, sequential = fit_mlp_ensembles(train_features, train_labels)
        independent_probs = np.column_stack([
            intrusion_probabilities(model, evaluation_features) for model in independent
        ])
        sequential_probs = np.column_stack([
            intrusion_probabilities(model, evaluation_features) for model in sequential
        ])

    xgboost = fit_sequential_experts(train_features, train_labels, EXPERT_COUNT)
    xgboost_probs = np.column_stack([intrusion_probabilities(model, evaluation_features) for model in xgboost])
    actual = evaluation_labels.to_numpy()
    print(f"Training rows: {len(train_labels):,} | Evaluation rows: {len(actual):,}")
    for name, probabilities in (
        ("Single MLP", independent_probs[:, :1]),
        ("Three independent MLPs", independent_probs),
        ("Three sequentially reweighted MLPs", sequential_probs),
        ("Single XGBoost", xgboost_probs[:, :1]),
        ("Two sequentially reweighted XGBoost experts", xgboost_probs[:, :2]),
        ("Three sequentially reweighted XGBoost experts", xgboost_probs),
    ):
        report_ensemble(name, probabilities, actual)


if __name__ == "__main__":
    main()
