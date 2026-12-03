"""Measure whether a Fuzzers specialist complements binary XGBoost on UNSW-NB15."""
from __future__ import annotations

from pathlib import Path

from sklearn.base import clone
from sklearn.model_selection import train_test_split

from reweighted_xgboost import THRESHOLD, intrusion_probabilities, make_xgboost_pipeline
from common import SEED, data_files, load_dataset, load_table, split_training
from train_model import create_model

DATASET = "unsw_nb15"


def main() -> None:
    features, labels, _, _ = load_dataset(DATASET)
    metadata = load_table(data_files(DATASET)[0], DATASET)
    fuzzers = metadata["attack_cat"].str.strip().str.casefold().eq("fuzzers")
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    _, evaluation_features, _, actual = train_test_split(
        validation_features, validation_labels, test_size=0.5, random_state=SEED, stratify=validation_labels,
    )
    baseline = make_xgboost_pipeline(train_features).fit(train_features, train_labels)
    specialist = clone(baseline).set_params(classifier=create_model("random_forest"))
    # Use attack category only to construct the specialist's training target.
    specialist_targets = fuzzers.loc[train_features.index].astype(int)
    specialist.fit(train_features, specialist_targets)

    baseline_alert = intrusion_probabilities(baseline, evaluation_features) >= THRESHOLD
    specialist_alert = intrusion_probabilities(specialist, evaluation_features) >= THRESHOLD
    actual_fuzzers = fuzzers.loc[evaluation_features.index].to_numpy()
    benign = actual.to_numpy() == 0
    missed_fuzzers = actual_fuzzers & ~baseline_alert
    recovered = missed_fuzzers & specialist_alert
    new_false_alarms = benign & ~baseline_alert & specialist_alert

    # A simple OR check shows the incremental effect of accepting every specialist alert.
    other_recovered = (~benign & ~actual_fuzzers & ~baseline_alert & specialist_alert).sum()
    report = f"""# UNSW-NB15 Fuzzers specialist

The Random Forest predicts Fuzzers versus all other flows. Both models train on the same {len(train_labels):,} rows, including {specialist_targets.sum():,} Fuzzers. Both use the standard 0.50 threshold and are evaluated on the same {len(actual):,} held-out validation rows as earlier router experiments. The test split does not contribute to these results.

| Metric | Count |
| --- | ---: |
| Actual Fuzzers | {actual_fuzzers.sum():,} |
| Fuzzers missed by XGBoost | {missed_fuzzers.sum():,} |
| Missed Fuzzers caught by the specialist | {recovered.sum():,} |
| Actual benign flows | {benign.sum():,} |
| Benign flows flagged by XGBoost | {(benign & baseline_alert).sum():,} |
| Benign flows flagged by the specialist | {(benign & specialist_alert).sum():,} |
| Benign flows flagged by the specialist alone | {new_false_alarms.sum():,} |
| Other missed intrusions flagged by the specialist | {other_recovered:,} |

If either model can trigger an intrusion alert, the combined decision recovers {recovered.sum() + other_recovered:,} missed intrusions and adds {new_false_alarms.sum():,} false alarms relative to XGBoost alone.
"""
    output = Path(__file__).with_name("fuzzers_specialist_results.md")
    output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
