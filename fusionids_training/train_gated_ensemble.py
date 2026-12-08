"""Train a gate that learns how much to trust each saved FusionIDS classifier."""
from __future__ import annotations

import argparse
import random

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

if __package__:
    from .common import (DATASETS, MODEL_ROOT, SEED, data_signature, load_dataset,
                         make_preprocessor, report_metrics, split_training)
    from .train_ensemble import MODEL_NAMES, intrusion_probabilities, load_base_models
else:
    from common import (DATASETS, MODEL_ROOT, SEED, data_signature, load_dataset,
                        make_preprocessor, report_metrics, split_training)
    from train_ensemble import MODEL_NAMES, intrusion_probabilities, load_base_models

GATE_EPOCHS = 80
BATCH_SIZE = 512
LEARNING_RATE = 0.001
PATIENCE = 10


class TrustGate(nn.Module):
    """Turn a sample and four predictions into four positive weights."""

    def __init__(self, input_count: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_count, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, len(MODEL_NAMES)),
        )

    def forward(self, inputs, expert_probabilities):
        weights = torch.softmax(self.layers(inputs), dim=1)
        combined = (weights * expert_probabilities).sum(dim=1)
        return combined, weights


def prepare_gate_inputs(preprocessor, scaler, features, expert_probabilities):
    # Apply the same saved preparation steps when training and testing.
    prepared = preprocessor.transform(features)
    if hasattr(prepared, "toarray"):
        prepared = prepared.toarray()
    prepared = np.asarray(prepared, dtype=np.float32)
    prepared = scaler.transform(prepared).astype(np.float32)
    return np.column_stack((prepared, expert_probabilities)).astype(np.float32)


def train_gate(dataset: str, retrain: bool = False):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(8, torch.get_num_threads()))

    features, labels, test_features, test_labels = load_dataset(dataset)
    base_features, validation_features, _, validation_labels = split_training(features, labels)
    models = load_base_models(dataset)
    gate_path = MODEL_ROOT / dataset / "gated_ensemble.joblib"

    # The base models never change. The gate learns from their held-out predictions.
    validation_probs = intrusion_probabilities(models, validation_features).astype(np.float32)
    test_probs = intrusion_probabilities(models, test_features).astype(np.float32)

    if gate_path.exists() and not retrain:
        saved = joblib.load(gate_path)
        if (saved.get("seed") != SEED or saved.get("signature") != data_signature(dataset)
                or saved.get("model_order") != MODEL_NAMES):
            raise ValueError("Saved gate does not match the current data or models. Run with --retrain.")
        preprocessor = saved["preprocessor"]
        scaler = saved["scaler"]
        gate = TrustGate(saved["input_count"])
        gate.load_state_dict(saved["state_dict"])
        print(f"Loaded saved gate: {gate_path}")
    else:
        # Fit preparation on the base training rows, never on test data.
        preprocessor = make_preprocessor(base_features, scale_numbers=True)
        prepared_base = preprocessor.fit_transform(base_features)
        if hasattr(prepared_base, "toarray"):
            prepared_base = prepared_base.toarray()
        scaler = StandardScaler()
        scaler.fit(np.asarray(prepared_base, dtype=np.float32))

        gate_inputs = prepare_gate_inputs(preprocessor, scaler, validation_features, validation_probs)
        train_indices, check_indices = train_test_split(
            np.arange(len(validation_labels)), test_size=0.20,
            random_state=SEED, stratify=validation_labels
        )
        gate = TrustGate(gate_inputs.shape[1])
        optimizer = torch.optim.Adam(gate.parameters(), lr=LEARNING_RATE)
        loss_function = nn.BCELoss()

        all_inputs = torch.from_numpy(gate_inputs)
        all_probs = torch.from_numpy(validation_probs)
        all_labels = torch.from_numpy(np.asarray(validation_labels, dtype=np.float32))
        generator = torch.Generator().manual_seed(SEED)
        best_loss = float("inf")
        best_state = None
        remaining_patience = PATIENCE

        # Stop when the separate gate-check portion stops improving.
        for epoch in range(GATE_EPOCHS):
            gate.train()
            shuffled = torch.as_tensor(train_indices)[torch.randperm(len(train_indices), generator=generator)]
            for batch in shuffled.split(BATCH_SIZE):
                optimizer.zero_grad()
                combined, _ = gate(all_inputs[batch], all_probs[batch])
                loss = loss_function(combined.clamp(1e-6, 1 - 1e-6), all_labels[batch])
                loss.backward()
                optimizer.step()

            gate.eval()
            with torch.no_grad():
                combined, _ = gate(all_inputs[check_indices], all_probs[check_indices])
                check_loss = loss_function(combined.clamp(1e-6, 1 - 1e-6), all_labels[check_indices]).item()

            if check_loss < best_loss - 1e-5:
                best_loss = check_loss
                best_state = {name: value.detach().clone() for name, value in gate.state_dict().items()}
                remaining_patience = PATIENCE
            else:
                remaining_patience -= 1
                if remaining_patience == 0:
                    break

        gate.load_state_dict(best_state)
        gate_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "state_dict": gate.state_dict(), "input_count": gate_inputs.shape[1],
            "preprocessor": preprocessor, "scaler": scaler,
            "seed": SEED, "signature": data_signature(dataset), "model_order": MODEL_NAMES,
        }, gate_path)
        print(f"Saved gate: {gate_path} (trained {epoch + 1} epochs)")

    # Evaluate only after training is complete.
    gate.eval()
    test_inputs = prepare_gate_inputs(preprocessor, scaler, test_features, test_probs)
    with torch.no_grad():
        combined, weights = gate(torch.from_numpy(test_inputs), torch.from_numpy(test_probs))
    predictions = (combined.numpy() >= 0.5).astype(int)
    report_metrics(f"{dataset} gated ensemble test", test_labels, predictions)

    weight_values = weights.numpy()
    label_values = np.asarray(test_labels)
    for class_value, class_name in [(0, "benign"), (1, "intrusion")]:
        matching = weight_values[label_values == class_value]
        if len(matching):
            print(f"Average weights for {class_name} samples:",
                  dict(zip(MODEL_NAMES, matching.mean(axis=0).round(4).tolist())))


def main():
    parser = argparse.ArgumentParser(description="Train or load an input-aware gated ensemble")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--retrain", action="store_true", help="Train the gate again")
    arguments = parser.parse_args()
    for dataset in (DATASETS if arguments.dataset == "all" else (arguments.dataset,)):
        print(f"\nBuilding input-aware gate for {dataset}")
        train_gate(dataset, arguments.retrain)


if __name__ == "__main__":
    main()
