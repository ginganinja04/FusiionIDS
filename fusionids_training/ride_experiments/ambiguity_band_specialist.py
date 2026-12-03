"""Compare two fusion rules for an ambiguity-band specialist on UNSW-NB15."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from reweighted_xgboost import THRESHOLD, intrusion_probabilities, make_xgboost_pipeline
from common import SEED, load_dataset, report_metrics, split_training
from train_model import create_model

DATASET = "unsw_nb15"
BAND_LOW = 0.35
BAND_HIGH = 0.65
FOLDS = 5


def in_band(probabilities):
    return (probabilities >= BAND_LOW) & (probabilities <= BAND_HIGH)


def main() -> None:
    features, labels, _, _ = load_dataset(DATASET)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    _, evaluation_features, _, evaluation_labels = train_test_split(
        validation_features, validation_labels, test_size=0.5, random_state=SEED, stratify=validation_labels,
    )
    baseline = make_xgboost_pipeline(train_features)

    # Each training score comes from a pipeline fitted without that row.
    print(f"Generating {FOLDS}-fold out-of-fold XGBoost scores")
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    training_scores = cross_val_predict(
        baseline, train_features, train_labels, cv=folds, method="predict_proba",
    )[:, 1]
    specialist_rows = in_band(training_scores)
    specialist_labels = train_labels.iloc[specialist_rows]
    if specialist_labels.nunique() != 2:
        raise ValueError("The fixed band must contain training rows from both classes.")
    print(f"Specialist training rows: {len(specialist_labels):,}/{len(train_labels):,} "
          f"(benign: {(specialist_labels == 0).sum():,}, intrusion: {(specialist_labels == 1).sum():,})")
    specialist = clone(baseline).set_params(classifier=create_model("random_forest"))
    specialist.fit(train_features.iloc[specialist_rows], specialist_labels)
    baseline.fit(train_features, train_labels)

    # Use the same routing rule for both fusion methods and retain scores outside the band.
    baseline_scores = intrusion_probabilities(baseline, evaluation_features)
    routed = in_band(baseline_scores)
    specialist_only = baseline_scores.copy()
    averaged = baseline_scores.copy()
    if routed.any():
        specialist_scores = intrusion_probabilities(specialist, evaluation_features.iloc[routed])
        specialist_only[routed] = specialist_scores
        averaged[routed] = (baseline_scores[routed] + specialist_scores) / 2

    actual = evaluation_labels.to_numpy()
    baseline_wrong = (baseline_scores >= THRESHOLD) != actual
    print(f"Fixed band: [{BAND_LOW:.2f}, {BAND_HIGH:.2f}]")
    print(f"Routed evaluation rows: {routed.sum():,}/{len(actual):,} ({routed.mean():.2%})")
    for name, scores in (
        ("XGBoost alone", baseline_scores),
        ("Specialist only inside band", specialist_only),
        ("Equal average inside band", averaged),
    ):
        predictions = scores >= THRESHOLD
        wrong = predictions != actual
        report_metrics(name, actual, predictions)
        print(f"Errors: {wrong.sum():,} | Errors inside band: {(wrong & routed).sum():,} | "
              f"Brier score: {brier_score_loss(actual, scores):.6f}")
        for label, error_name in ((1, "Missed intrusions"), (0, "False alarms")):
            rows = routed & (actual == label)
            fixed = (rows & baseline_wrong & ~wrong).sum()
            introduced = (rows & ~baseline_wrong & wrong).sum()
            print(f"{error_name} inside band: fixed {fixed:,}, introduced {introduced:,}")


if __name__ == "__main__":
    main()
