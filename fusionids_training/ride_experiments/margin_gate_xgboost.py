"""Tune a specialist-switch margin for the single XGBoost gate on UNSW-NB15."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from single_gate_xgboost import DATASET, EXPERT_COUNT, fit_gate, gate_scores
from sequential_xgboost_router import fit_sequential_experts
from reweighted_xgboost import THRESHOLD, intrusion_probabilities
from common import SEED, load_dataset, report_metrics, split_training


def select_experts(scores, margin):
    best = scores.argmax(axis=1)
    advantage = scores[np.arange(len(scores)), best] - scores[:, 0]
    return np.where(advantage > margin, best, 0)


def main() -> None:
    features, labels, _, _ = load_dataset(DATASET)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    gate_features, remaining_features, gate_labels, remaining_labels = train_test_split(
        validation_features, validation_labels, test_size=0.5, random_state=SEED, stratify=validation_labels,
    )
    tune_features, evaluation_features, tune_labels, evaluation_labels = train_test_split(
        remaining_features, remaining_labels, test_size=0.5, random_state=SEED, stratify=remaining_labels,
    )
    experts = fit_sequential_experts(train_features, train_labels, EXPERT_COUNT)
    gate = fit_gate(experts, gate_features, gate_labels)
    preprocessor = experts[0].named_steps["prepare"]

    # Cache expert predictions to compare margin candidates on tuning rows.
    tune_scores = gate_scores(gate, preprocessor, tune_features)
    tune_predictions = np.column_stack([
        intrusion_probabilities(expert, tune_features) >= THRESHOLD for expert in experts
    ])
    tune_rows = np.arange(len(tune_labels))
    tune_actual = tune_labels.to_numpy()
    candidates = []
    for margin in np.linspace(0, 1, 101):
        chosen = select_experts(tune_scores, margin)
        errors = np.count_nonzero(tune_predictions[tune_rows, chosen] != tune_actual)
        switches = np.count_nonzero(chosen)
        candidates.append((errors, switches, margin))
    # Minimize errors, then prefer fewer switches and the smallest equivalent margin.
    tune_errors, tune_switches, margin = min(candidates)
    print(f"Gate training: {len(gate_labels):,} | Margin tuning: {len(tune_labels):,} | "
          f"Evaluation: {len(evaluation_labels):,}")
    print(f"Selected margin: {margin:.2f} | Tuning errors: {tune_errors:,} | Switches: {tune_switches:,}")
    print(f"Tuning errors at margin 0.00: {candidates[0][0]:,} | XGBoost alone: {candidates[-1][0]:,}")

    evaluation_scores = gate_scores(gate, preprocessor, evaluation_features)
    actual = evaluation_labels.to_numpy()
    baseline_probs = intrusion_probabilities(experts[0], evaluation_features)
    baseline_wrong = (baseline_probs >= THRESHOLD) != actual
    for name, chosen in (
        ("XGBoost alone", np.zeros(len(actual), dtype=int)),
        ("Original gate", select_experts(evaluation_scores, 0)),
        ("Margin gate", select_experts(evaluation_scores, margin)),
    ):
        probabilities = baseline_probs.copy()
        for index, expert in enumerate(experts[1:], start=1):
            rows = chosen == index
            if rows.any():
                probabilities[rows] = intrusion_probabilities(expert, evaluation_features.iloc[rows])
        predictions = probabilities >= THRESHOLD
        wrong = predictions != actual
        report_metrics(name, actual, predictions)
        print(f"Errors: {wrong.sum():,} | Fixed: {(baseline_wrong & ~wrong).sum():,} | "
              f"Introduced: {(~baseline_wrong & wrong).sum():,}")
        print(f"Brier score: {brier_score_loss(actual, probabilities):.6f} | "
              f"Specialist selections: {np.count_nonzero(chosen):,}/{len(actual):,}")


if __name__ == "__main__":
    main()
