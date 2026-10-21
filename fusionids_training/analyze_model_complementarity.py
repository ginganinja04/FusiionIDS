"""Compare saved FusionIDS classifiers and find opportunities for model fusion."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from common import DATASETS, MODEL_ROOT, SEED, data_signature, load_dataset
from train_ensemble import MODEL_NAMES, intrusion_probabilities, load_base_models

THRESHOLD = 0.5


def evaluate_predictions(name, actual, predicted):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "method": name,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def load_gate_predictions(dataset, test_features, expert_probabilities):
    """Use the same preparation and gate weights as the training script."""
    gate_path = MODEL_ROOT / dataset / "gated_ensemble.joblib"
    if not gate_path.exists():
        print("No saved gate found; skipping gate diagnostics.")
        return None, None, None

    import torch
    from train_gated_ensemble import TrustGate, prepare_gate_inputs

    saved = joblib.load(gate_path)
    if (saved.get("seed") != SEED or saved.get("signature") != data_signature(dataset)
            or tuple(saved.get("model_order", ())) != tuple(MODEL_NAMES)):
        print("Saved gate does not match current data/settings; skipping gate diagnostics.")
        return None, None, None

    gate = TrustGate(saved["input_count"])
    gate.load_state_dict(saved["state_dict"])
    gate.eval()

    prepared = prepare_gate_inputs(
        saved["preprocessor"], saved["scaler"], test_features,
        expert_probabilities.astype(np.float32),
    )

    # Process batches so the analysis doesn't create large temporary tensors.
    all_probabilities = []
    all_weights = []
    with torch.no_grad():
        for start in range(0, len(prepared), 4096):
            end = start + 4096
            inputs = torch.from_numpy(prepared[start:end])
            probabilities = torch.from_numpy(expert_probabilities[start:end].astype(np.float32))
            combined, weights = gate(inputs, probabilities)
            all_probabilities.append(combined.numpy())
            all_weights.append(weights.numpy())

    final_probabilities = np.concatenate(all_probabilities)
    final_weights = np.vstack(all_weights)
    return final_probabilities, (final_probabilities >= THRESHOLD).astype(int), final_weights


def analyze_dataset(dataset, output_folder, include_gate):
    print(f"\n{'=' * 70}\nModel complementarity: {dataset}\n{'=' * 70}")
    _, _, test_features, test_labels = load_dataset(dataset)
    actual = np.asarray(test_labels, dtype=int)

    models = load_base_models(dataset)
    probabilities = intrusion_probabilities(models, test_features)
    predictions = (probabilities >= THRESHOLD).astype(int)
    correct = predictions == actual[:, None]
    correct_count = correct.sum(axis=1)

    xgb_index = MODEL_NAMES.index("xgboost")
    xgb_wrong = ~correct[:, xgb_index]
    other_correct = correct[:, np.arange(len(MODEL_NAMES)) != xgb_index].any(axis=1)
    recoverable = xgb_wrong & other_correct
    all_wrong = correct_count == 0

    # This oracle picks a correct expert whenever one exists; it uses true labels.
    # It is only a theoretical comparison and cannot be used for real predictions.
    oracle_predictions = np.where(all_wrong, 1 - actual, actual)
    results = [evaluate_predictions(name, actual, predictions[:, index])
               for index, name in enumerate(MODEL_NAMES)]
    results.append(evaluate_predictions("oracle_expert_selector", actual, oracle_predictions))

    print(f"Test samples: {len(actual):,}")
    for number_correct in range(len(MODEL_NAMES) + 1):
        print(f"Exactly {number_correct} experts correct: {(correct_count == number_correct).sum():,}")

    print(f"\nXGBoost wrong, another expert correct: {recoverable.sum():,}")
    print(f"XGBoost uniquely correct: {(correct[:, xgb_index] & (correct_count == 1)).sum():,}")
    print(f"All four experts wrong: {all_wrong.sum():,}")

    for class_label, class_name in ((0, "Benign"), (1, "Intrusion")):
        mask = actual == class_label
        print(f"\n{class_name} samples ({mask.sum():,}):")
        print(f"  All four wrong: {(all_wrong & mask).sum():,}")
        print(f"  XGBoost errors another expert could correct: {(recoverable & mask).sum():,}")

    print("\nXGBoost errors corrected by each other model (overlap is possible):")
    for index, name in enumerate(MODEL_NAMES):
        if name != "xgboost":
            print(f"  {name}: {(xgb_wrong & correct[:, index]).sum():,}")

    details = pd.DataFrame({
        "sample_index": np.arange(len(actual)),
        "actual_label": actual,
        "correct_expert_count": correct_count,
        "all_experts_wrong": all_wrong,
        "xgboost_recoverable_error": recoverable,
    })
    for index, name in enumerate(MODEL_NAMES):
        details[f"{name}_probability"] = probabilities[:, index]
        details[f"{name}_prediction"] = predictions[:, index]
        details[f"{name}_correct"] = correct[:, index]

    if include_gate:
        gate_probs, gate_predictions, gate_weights = load_gate_predictions(dataset, test_features, probabilities)
        if gate_predictions is not None:
            results.append(evaluate_predictions("gated_ensemble", actual, gate_predictions))
            details["gate_probability"] = gate_probs
            details["gate_prediction"] = gate_predictions
            details["gate_correct"] = gate_predictions == actual
            for index, name in enumerate(MODEL_NAMES):
                details[f"gate_weight_{name}"] = gate_weights[:, index]

            corrected = recoverable & (gate_predictions == actual)
            missed = recoverable & (gate_predictions != actual)
            print(f"\nGate corrected recoverable XGBoost errors: {corrected.sum():,} / {recoverable.sum():,}")
            print(f"Gate missed recoverable XGBoost errors: {missed.sum():,}")
            if recoverable.any():
                print(f"Gate recovery rate: {corrected.sum() / recoverable.sum():.2%}")
            for class_label, class_name in ((0, "Benign"), (1, "Intrusion")):
                mask = recoverable & (actual == class_label)
                print(f"  {class_name}: corrected {(corrected & mask).sum():,} / {mask.sum():,}")
            details["gate_corrected_xgboost_error"] = corrected

    output_folder.mkdir(parents=True, exist_ok=True)
    details_path = output_folder / f"{dataset}_sample_details.csv"
    metrics_path = output_folder / f"{dataset}_metrics.csv"
    details.to_csv(details_path, index=False)
    metrics = pd.DataFrame(results)
    metrics.to_csv(metrics_path, index=False)

    print("\nPerformance comparison:")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved sample details: {details_path}")
    print(f"Saved metrics: {metrics_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze where saved FusionIDS models agree or disagree")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--no-gate", action="store_true", help="Skip loading the saved gating network")
    parser.add_argument("--output", type=Path, default=MODEL_ROOT.parent / "analysis_results")
    args = parser.parse_args()

    for dataset in (DATASETS if args.dataset == "all" else (args.dataset,)):
        analyze_dataset(dataset, args.output, not args.no_gate)


if __name__ == "__main__":
    main()
