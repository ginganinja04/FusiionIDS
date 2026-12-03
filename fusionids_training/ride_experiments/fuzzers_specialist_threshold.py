"""Tune a Fuzzers alert threshold with separate tuning and evaluation folds."""
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from fuzzers_specialist import DATASET
from xgboost_error_audit import FOLDS
from reweighted_xgboost import THRESHOLD, intrusion_probabilities, make_xgboost_pipeline
from common import SEED, data_files, load_dataset, load_table
from train_model import create_model


def tune_threshold(scores, missed_fuzzers, cleared_benign):
    budget = np.count_nonzero(cleared_benign & (scores >= THRESHOLD)) // 2
    candidates = np.r_[THRESHOLD, np.unique(scores[scores > THRESHOLD]), np.inf]
    choices = []
    for threshold in candidates:
        alert = scores >= threshold
        false_alarms = np.count_nonzero(alert & cleared_benign)
        if false_alarms <= budget:
            recovered = np.count_nonzero(alert & missed_fuzzers)
            choices.append((-recovered, false_alarms, threshold))
    _, _, threshold = min(choices)
    return threshold, budget


def main() -> None:
    features, labels, _, _ = load_dataset(DATASET)
    metadata = load_table(data_files(DATASET)[0], DATASET)
    fuzzers = metadata["attack_cat"].str.strip().str.casefold().eq("fuzzers").to_numpy()
    benign = labels.to_numpy() == 0
    baseline = make_xgboost_pipeline(features)
    specialist = clone(baseline).set_params(classifier=create_model("random_forest"))
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(features, labels))
    fold_results = []
    totals = np.zeros((2, 3), dtype=int)
    missed_fuzzers_total = 0
    unfused_errors = 0

    for index, (outer_train, evaluation) in enumerate(folds):
        print(f"Tuning and evaluating audit fold {index + 1}/{FOLDS}")
        tuning = folds[(index + 1) % FOLDS][1]
        # Tuning scores come from models fitted without either held-out fold.
        inner_train = np.setdiff1d(outer_train, tuning, assume_unique=True)
        baseline.fit(features.iloc[inner_train], labels.iloc[inner_train])
        specialist.fit(features.iloc[inner_train], fuzzers[inner_train].astype(int))
        tuning_clear = intrusion_probabilities(baseline, features.iloc[tuning]) < THRESHOLD
        tuning_scores = intrusion_probabilities(specialist, features.iloc[tuning])
        threshold, budget = tune_threshold(tuning_scores, tuning_clear & fuzzers[tuning],
                                           tuning_clear & benign[tuning])

        # Restore the full four-fold training set to match the original audit evaluation.
        baseline.fit(features.iloc[outer_train], labels.iloc[outer_train])
        specialist.fit(features.iloc[outer_train], fuzzers[outer_train].astype(int))
        cleared = intrusion_probabilities(baseline, features.iloc[evaluation]) < THRESHOLD
        scores = intrusion_probabilities(specialist, features.iloc[evaluation])
        missed = cleared & fuzzers[evaluation]
        missed_fuzzers_total += missed.sum()
        unfused_errors += np.count_nonzero(cleared != benign[evaluation])
        for row, cutoff in enumerate((THRESHOLD, threshold)):
            added = cleared & (scores >= cutoff)
            totals[row] += [np.count_nonzero(added & missed),
                            np.count_nonzero(added & ~benign[evaluation] & ~fuzzers[evaluation]),
                            np.count_nonzero(added & benign[evaluation])]
        fold_results.append(f"| {index + 1} | {(index + 1) % FOLDS + 1} | {threshold:.4g} | {budget:,} |")

    report = ["# UNSW-NB15 Fuzzers specialist threshold tuning", "",
              "For each audit evaluation fold, the next fold in rotation was reserved for threshold tuning. "
              "The tuning models fit on the other three folds. The selected cutoff maximized recovered Fuzzers "
              "within half the new false alarms of the 0.50 cutoff, breaking ties by fewer false alarms and "
              "then a lower cutoff. An infinite cutoff disables specialist alerts. The models were refitted "
              "on all four non-evaluation folds before applying the frozen cutoff. The false-alarm budget "
              "applied on the tuning fold.", "",
              "| Evaluation fold | Tuning fold | Specialist cutoff | Tuning false-alarm budget |",
              "| ---: | ---: | ---: | ---: |", *fold_results, "",
              f"Evaluation reproduced {missed_fuzzers_total:,} baseline Fuzzers misses and {unfused_errors:,} total errors.", "",
              "| Alert rule | Fuzzers recovered | Other intrusions recovered | New false alarms | Total errors |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, (recovered, other, false_alarms) in zip(("Fixed 0.50", "Tuned per fold"), totals):
        errors = unfused_errors - recovered - other + false_alarms
        report.append(f"| {name} | {recovered:,} | {other:,} | {false_alarms:,} | {errors:,} |")
    output = Path(__file__).with_name("fuzzers_specialist_threshold_results.md")
    output.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
