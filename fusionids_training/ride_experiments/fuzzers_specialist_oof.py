"""Evaluate the Fuzzers specialist on the exact folds of the XGBoost audit."""
from pathlib import Path

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from fuzzers_specialist import DATASET
from xgboost_error_audit import FOLDS
from reweighted_xgboost import THRESHOLD, make_xgboost_pipeline
from common import SEED, data_files, load_dataset, load_table
from train_model import create_model


def main() -> None:
    features, labels, _, _ = load_dataset(DATASET)
    metadata = load_table(data_files(DATASET)[0], DATASET)
    fuzzers = metadata["attack_cat"].str.strip().str.casefold().eq("fuzzers").to_numpy()
    benign = labels.to_numpy() == 0

    # Split once on the binary labels so the specialist uses the audit's exact folds.
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(features, labels))
    baseline = make_xgboost_pipeline(features)
    specialist = clone(baseline).set_params(classifier=create_model("random_forest"))
    print("Scoring XGBoost on the audit folds")
    baseline_alert = cross_val_predict(
        baseline, features, labels, cv=folds, method="predict_proba",
    )[:, 1] >= THRESHOLD
    print("Scoring the Fuzzers specialist on the same folds")
    specialist_alert = cross_val_predict(
        specialist, features, fuzzers.astype(int), cv=folds, method="predict_proba",
    )[:, 1] >= THRESHOLD

    missed_fuzzers = (fuzzers & ~baseline_alert).sum()
    recovered = (fuzzers & ~baseline_alert & specialist_alert).sum()
    other_recovered = (~benign & ~fuzzers & ~baseline_alert & specialist_alert).sum()
    new_false_alarms = (benign & ~baseline_alert & specialist_alert).sum()
    baseline_misses = (~benign & ~baseline_alert).sum()
    baseline_false_alarms = (benign & baseline_alert).sum()
    report = f"""# UNSW-NB15 Fuzzers specialist on the audit folds

Both models used the same five stratified folds as the XGBoost error audit (seed {SEED}). Every prediction was produced by a model trained on the other four folds. The Random Forest predicts Fuzzers versus all other flows. Both alert thresholds are {THRESHOLD:.2f}. The official test split did not contribute predictions or counts.

| Metric | Count |
| --- | ---: |
| Training-partition rows scored out of fold | {len(labels):,} |
| Actual Fuzzers | {fuzzers.sum():,} |
| Fuzzers missed by XGBoost | {missed_fuzzers:,} |
| Missed Fuzzers caught by the specialist | {recovered:,} |
| Other missed intrusions flagged by the specialist | {other_recovered:,} |
| Actual benign flows | {benign.sum():,} |
| Benign flows flagged by the specialist | {(benign & specialist_alert).sum():,} |
| New false alarms from the specialist | {new_false_alarms:,} |

| Decision rule | Missed intrusions | False alarms | Total errors |
| --- | ---: | ---: | ---: |
| XGBoost alone | {baseline_misses:,} | {baseline_false_alarms:,} | {baseline_misses + baseline_false_alarms:,} |
| Alert if either model flags the flow | {baseline_misses - recovered - other_recovered:,} | {baseline_false_alarms + new_false_alarms:,} | {baseline_misses + baseline_false_alarms - recovered - other_recovered + new_false_alarms:,} |
"""
    output = Path(__file__).with_name("fuzzers_specialist_oof_results.md")
    output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
