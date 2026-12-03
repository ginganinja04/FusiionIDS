"""Audit missed intrusions using training-side out-of-fold XGBoost scores."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from reweighted_xgboost import THRESHOLD, make_xgboost_pipeline
from common import DATASETS, SEED, data_files, load_dataset, load_table

DATASET = "unsw_nb15"
FOLDS = 5
SCORE_BINS = [0.0, 0.1, 0.25, 0.35, 0.45, 0.5, 0.65, 0.9, 1.0, np.inf]
AUDIT_COLUMNS = {
    "unsw_nb15": ("UNSW-NB15", [("Attack family", "attack_cat"), ("Protocol", "proto"), ("Service", "service")]),
    "nsl_kdd": ("NSL-KDD", [("Attack type", "label"), ("Protocol", "protocol_type"), ("Service", "service")]),
    "cic_ids2017": ("CIC-IDS2017", [("Attack type", "Label"), ("Destination port", "Destination Port")]),
}


def summarize(flows, column):
    return (flows.groupby(column, observed=True)["missed"]
            .agg(intrusions="size", misses="sum")
            .sort_values(["misses", "intrusions"], ascending=False))


def run_audit(dataset: str) -> None:
    name, groups = AUDIT_COLUMNS[dataset]
    features, labels, _, _ = load_dataset(dataset)
    metadata = load_table(data_files(dataset)[0], dataset)
    baseline = make_xgboost_pipeline(features)
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    print(f"Scoring {len(labels):,} training rows with {FOLDS} out-of-fold fits")
    scores = cross_val_predict(baseline, features, labels, cv=folds, method="predict_proba")[:, 1]
    flows = metadata.loc[labels == 1, [column for _, column in groups]].copy()
    for column in flows.select_dtypes(exclude=np.number).columns:
        flows[column] = (flows[column].fillna("(missing)").astype(str).str.strip()
                         .str.replace("\ufffd", "-", regex=False))
    if dataset == "cic_ids2017":
        flows["Destination Port"] = flows["Destination Port"].astype("Int64").astype(str).replace("<NA>", "(missing)")
    intrusion_scores = scores[labels.to_numpy() == 1]
    flows["missed"] = intrusion_scores < THRESHOLD
    flows["score range"] = pd.cut(intrusion_scores, SCORE_BINS, right=False, labels=[
        "[0.00, 0.10)", "[0.10, 0.25)", "[0.25, 0.35)", "[0.35, 0.45)",
        "[0.45, 0.50)", "[0.50, 0.65)", "[0.65, 0.90)", "[0.90, 1.00)", "1.00",
    ])
    misses = int(flows["missed"].sum())
    report = [
        f"# {name} XGBoost missed-intrusion audit", "",
        f"Five stratified folds (seed {SEED}) scored all {len(labels):,} rows in the repository's training "
        f"partition. Each score came from a pipeline fitted on the other four folds. At threshold "
        f"{THRESHOLD:.2f}, XGBoost missed **{misses:,} of {len(flows):,} intrusions "
        f"({misses / len(flows):.2%})**. The test split did not contribute scores or counts.", "",
        "Miss rate uses the number of true intrusions in each group. Share of misses uses all missed "
        "intrusions as its denominator. Groups are separate views of the same flows. Attack labels are "
        "used only for reporting.", "",
    ]
    for title, column in [*groups, ("XGBoost intrusion score", "score range")]:
        summary = summarize(flows, column)
        if column == "score range":
            summary = summary.sort_index()
        report.extend([f"## {title}", "", "| Group | Intrusions | Misses | Miss rate | Share of misses |",
                       "| --- | ---: | ---: | ---: | ---: |"])
        for group, count, missed in summary.itertuples():
            share = missed / misses if misses else 0
            report.append(f"| {group} | {count:,} | {missed:,} | {missed / count:.2%} | {share:.2%} |")
        report.append("")
    filename = "xgboost_error_audit_results.md" if dataset == DATASET else f"xgboost_error_audit_{dataset}_results.md"
    output = Path(__file__).with_name(filename)
    output.write_text("\n".join(report), encoding="utf-8")
    print(f"Missed intrusions: {misses:,}/{len(flows):,}")
    print(f"Saved audit: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=DATASET)
    run_audit(parser.parse_args().dataset)
