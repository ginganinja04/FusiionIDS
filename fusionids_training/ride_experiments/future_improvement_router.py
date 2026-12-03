"""Train a router to predict whether adding Random Forest improves the average."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from reweighted_xgboost import THRESHOLD, fit_experts, intrusion_probabilities
from common import SEED, report_metrics

DATASET = "unsw_nb15"


def router_inputs(baseline, features, probabilities):
    prepared = baseline.named_steps["prepare"].transform(features)
    return np.column_stack((prepared, probabilities))


def compare_router(baseline, combined_probabilities, features, labels, always_name: str) -> None:
    router_features, evaluation_features, router_labels, evaluation_labels = train_test_split(
        features, labels, test_size=0.5, random_state=SEED, stratify=labels,
    )

    # Score both frozen experts to label whether the combined prediction improves each row.
    router_baseline = intrusion_probabilities(baseline, router_features)
    router_combined = combined_probabilities(router_features, router_baseline)
    actual = router_labels.to_numpy()
    improves = (router_combined - actual) ** 2 < (router_baseline - actual) ** 2
    router = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
    router.fit(router_inputs(baseline, router_features, router_baseline), improves)
    print(f"Router training rows: {len(improves):,} | Improvement targets: {improves.sum():,}")

    # The routing decision uses traffic features and the first expert's score only.
    baseline_probs = intrusion_probabilities(baseline, evaluation_features)
    route = router.predict(router_inputs(baseline, evaluation_features, baseline_probs))
    routed_probs = baseline_probs.astype(float)
    if route.any():
        routed_probs[route] = combined_probabilities(evaluation_features.iloc[route], baseline_probs[route])

    # Evaluate the full two-expert prediction separately on the same rows.
    combined_probs = combined_probabilities(evaluation_features, baseline_probs)
    actual = evaluation_labels.to_numpy()
    baseline_wrong = (baseline_probs >= THRESHOLD) != actual
    for name, probabilities, calls in (
        ("XGBoost alone", baseline_probs, 0),
        (always_name, combined_probs, len(actual)),
        ("Future-improvement router", routed_probs, route.sum()),
    ):
        predictions = probabilities >= THRESHOLD
        wrong = predictions != actual
        report_metrics(name, actual, predictions)
        print(f"Brier score: {brier_score_loss(actual, probabilities):.6f}")
        print(f"Second expert calls: {calls:,}/{len(actual):,} ({calls / len(actual):.2%})")
        print(f"Errors: {wrong.sum():,} | Fixed: {(baseline_wrong & ~wrong).sum():,} | "
              f"Introduced: {(~baseline_wrong & wrong).sum():,}")


def main(second_model: str = "random_forest", dataset: str = DATASET) -> None:
    baseline, specialist, features, labels = fit_experts(dataset, second_model)

    def averaged_probabilities(rows, baseline_probs):
        return (baseline_probs + intrusion_probabilities(specialist, rows)) / 2

    compare_router(baseline, averaged_probabilities, features, labels, "Always averaging")


if __name__ == "__main__":
    main()
