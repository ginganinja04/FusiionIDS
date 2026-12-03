"""Train and evaluate K sequentially reweighted XGBoost experts."""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from future_improvement_router import DATASET, router_inputs
from reweighted_xgboost import ERROR_WEIGHT, THRESHOLD, intrusion_probabilities, make_xgboost_pipeline
from common import DATASETS, SEED, load_dataset, report_metrics, split_training


def fit_sequential_experts(features, labels, expert_count):
    experts = []
    total = np.zeros(len(labels))
    for index in range(expert_count):
        print(f"Training expert {index + 1}/{expert_count}")
        expert = make_xgboost_pipeline(features)
        if index == 0:
            expert.fit(features, labels)
        else:
            # Each specialist emphasizes errors of the current equal average.
            weights = 1 + ERROR_WEIGHT * np.abs(labels.to_numpy() - total / index)
            expert.fit(features, labels, classifier__sample_weight=weights / weights.mean())
        experts.append(expert)
        if index + 1 < expert_count:
            total += intrusion_probabilities(expert, features)
    return experts


def fit_routers(experts, features, labels):
    if len(experts) == 1:
        return []
    probabilities = np.column_stack([intrusion_probabilities(expert, features) for expert in experts])
    means = np.cumsum(probabilities, axis=1, dtype=float) / np.arange(1, len(experts) + 1)
    errors = (means - labels.to_numpy()[:, None]) ** 2
    routers = []
    for index in range(len(experts) - 1):
        # Continue when any future prefix strictly improves squared probability error.
        improves = np.any(errors[:, index + 1:] < errors[:, [index]], axis=1)
        inputs = router_inputs(experts[0], features, probabilities[:, :index + 1])
        router = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
        router.fit(inputs, improves)
        routers.append(router)
        print(f"Router {index + 1} positive targets: {improves.sum():,}/{len(labels):,}")
    return routers


def predict_routed(experts, routers, features):
    scores = np.empty((len(features), len(experts)))
    probabilities = np.empty(len(features))
    calls = np.zeros(len(features), dtype=int)
    active = np.arange(len(features))
    for index, expert in enumerate(experts):
        if not active.size:
            break
        rows = features.iloc[active]
        scores[active, index] = intrusion_probabilities(expert, rows)
        prefix = scores[active, :index + 1]
        probabilities[active] = prefix.mean(axis=1)
        calls[active] += 1
        if index < len(routers):
            # Only rows that continue are passed to the next expert.
            active = active[routers[index].predict(router_inputs(experts[0], rows, prefix))]
    return probabilities, calls


def run_experiment(dataset: str, expert_count: int) -> None:
    features, labels, _, _ = load_dataset(dataset)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    router_features, evaluation_features, router_labels, evaluation_labels = train_test_split(
        validation_features, validation_labels, test_size=0.5, random_state=SEED, stratify=validation_labels,
    )
    experts = fit_sequential_experts(train_features, train_labels, expert_count)
    routers = fit_routers(experts, router_features, router_labels)
    routed, calls = predict_routed(experts, routers, evaluation_features)

    # Evaluate each always-run prefix on the same rows as routed inference.
    full_scores = np.column_stack([intrusion_probabilities(expert, evaluation_features) for expert in experts])
    actual = evaluation_labels.to_numpy()
    print(f"Router training rows: {len(router_labels):,} | Evaluation rows: {len(actual):,}")
    comparisons = [(f"First {k} expert(s)", full_scores[:, :k].mean(axis=1, dtype=float), float(k))
                   for k in range(1, expert_count + 1)]
    comparisons.append(("Routed", routed, calls.mean()))
    for name, probabilities, mean_calls in comparisons:
        predictions = probabilities >= THRESHOLD
        report_metrics(name, actual, predictions)
        print(f"Errors: {np.count_nonzero(predictions != actual):,} | "
              f"Brier score: {brier_score_loss(actual, probabilities):.6f} | "
              f"Mean experts run: {mean_calls:.4f}")
    for k in range(1, expert_count + 1):
        print(f"Routed rows stopping after expert {k}: {np.count_nonzero(calls == k):,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=DATASET)
    parser.add_argument("--k", type=int, default=3, help="Number of experts to train (default: 3)")
    arguments = parser.parse_args()
    if arguments.k < 1:
        parser.error("--k must be at least 1")
    run_experiment(arguments.dataset, arguments.k)


if __name__ == "__main__":
    main()
