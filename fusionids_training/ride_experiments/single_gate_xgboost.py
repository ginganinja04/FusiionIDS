"""Compare a feature-only expert gate with sequential routing on UNSW-NB15."""
from __future__ import annotations

from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from sequential_xgboost_router import fit_routers, fit_sequential_experts, predict_routed
from reweighted_xgboost import THRESHOLD, intrusion_probabilities
from common import SEED, load_dataset, report_metrics, split_training

DATASET = "unsw_nb15"
EXPERT_COUNT = 3


def fit_gate(experts, gate_features, gate_labels):
    # Each output is a binary correctness target. Multiple experts can be right.
    scores = np.column_stack([intrusion_probabilities(expert, gate_features) for expert in experts])
    correct = (scores >= THRESHOLD) == gate_labels.to_numpy()[:, None]
    preprocessor = experts[0].named_steps["prepare"]
    gate = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
    gate.fit(preprocessor.transform(gate_features), correct)
    return gate


def gate_scores(gate, preprocessor, features):
    return np.column_stack([
        probabilities[:, -1] if classes[-1] else np.zeros(len(features))
        for probabilities, classes in zip(gate.predict_proba(preprocessor.transform(features)), gate.classes_)
    ])


def main() -> None:
    features, labels, _, _ = load_dataset(DATASET)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    gate_features, evaluation_features, gate_labels, evaluation_labels = train_test_split(
        validation_features, validation_labels, test_size=0.5, random_state=SEED, stratify=validation_labels,
    )
    experts = fit_sequential_experts(train_features, train_labels, EXPERT_COUNT)
    routers = fit_routers(experts, gate_features, gate_labels)
    routed_probs, routed_calls = predict_routed(experts, routers, evaluation_features)
    gate = fit_gate(experts, gate_features, gate_labels)
    preprocessor = experts[0].named_steps["prepare"]

    # Select from traffic features alone. Argmax breaks ties in training order.
    started = perf_counter()
    selected = gate_scores(gate, preprocessor, evaluation_features).argmax(axis=1)
    gate_seconds = perf_counter() - started

    # Run only the chosen expert for each row in the single-gate path.
    gated_probs = np.empty(len(evaluation_features))
    for index, expert in enumerate(experts):
        rows = selected == index
        if rows.any():
            gated_probs[rows] = intrusion_probabilities(expert, evaluation_features.iloc[rows])
        print(f"Gate selected expert {index + 1}: {rows.sum():,}/{len(rows):,}")
    print(f"Gate selection batch time (including preprocessing): {gate_seconds:.4f} s")

    full_scores = np.column_stack([intrusion_probabilities(expert, evaluation_features) for expert in experts])
    actual = evaluation_labels.to_numpy()
    baseline_wrong = (full_scores[:, 0] >= THRESHOLD) != actual
    print(f"Gate training rows: {len(gate_labels):,} | Evaluation rows: {len(actual):,}")
    print(f"Single-expert oracle errors: {np.count_nonzero(((full_scores >= THRESHOLD) != actual[:, None]).all(axis=1)):,}")
    for name, scores, mean_calls in (
        ("XGBoost alone", full_scores[:, 0], 1.0),
        ("Always average all three", full_scores.mean(axis=1, dtype=float), float(EXPERT_COUNT)),
        ("Sequential router", routed_probs, routed_calls.mean()),
        ("Single gate", gated_probs, 1.0),
    ):
        predictions = scores >= THRESHOLD
        wrong = predictions != actual
        report_metrics(name, actual, predictions)
        print(f"Errors: {wrong.sum():,} | Fixed: {(baseline_wrong & ~wrong).sum():,} | "
              f"Introduced: {(~baseline_wrong & wrong).sum():,}")
        print(f"Brier score: {brier_score_loss(actual, scores):.6f} | Mean experts run: {mean_calls:.4f}")


if __name__ == "__main__":
    main()
