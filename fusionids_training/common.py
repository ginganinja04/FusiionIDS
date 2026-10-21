"""Shared data loading, preprocessing, and saved-model helpers for FusionIDS."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data"
MODEL_ROOT = ROOT / "saved_models"
SEED = 42
VALIDATION_SIZE = 0.20
DATASETS = ("cic_ids2017", "unsw_nb15", "nsl_kdd")

NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level",
]


def data_files(dataset: str) -> tuple[Path, Path]:
    if dataset == "cic_ids2017":
        folder = DATA_ROOT / dataset
        return folder / "cic_ids2017_train.csv", folder / "cic_ids2017_test.csv"
    if dataset == "unsw_nb15":
        folder = DATA_ROOT / dataset
        return folder / "UNSW_NB15_training-set.csv", folder / "UNSW_NB15_testing-set.csv"
    if dataset == "nsl_kdd":
        folder = DATA_ROOT / dataset
        def find(name: str) -> Path:
            matches = sorted(p for p in folder.rglob("*") if p.is_file() and p.name.lower() == name.lower())
            if not matches:
                raise FileNotFoundError(f"Missing {name} under {folder}")
            return matches[0]
        return find("KDDTrain+.txt"), find("KDDTest+.txt")
    raise ValueError(f"Unknown dataset: {dataset}. Choose from {DATASETS}")


def data_signature(dataset: str) -> str:
    """Identify source files so changed datasets do not silently reuse old models."""
    paths = data_files(dataset)
    details = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    settings = (SEED, VALIDATION_SIZE, dataset, details)
    return hashlib.sha256(repr(settings).encode()).hexdigest()[:16]


def load_table(path: Path, dataset: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}. Run the dataset download script first.")
    if dataset == "nsl_kdd":
        table = pd.read_csv(path, header=None)
        if table.shape[1] not in (42, 43):
            raise ValueError(f"Unexpected NSL-KDD column count ({table.shape[1]}) in {path}")
        table.columns = NSL_COLUMNS[:table.shape[1]]
    else:
        print(f"Loading dataset file: {path}")

        if dataset == "unsw_nb15":
            table = pd.read_csv(
                path,
                compression="zip",
                low_memory=False
            )
        else:
            table = pd.read_csv(
                path,
                low_memory=False
            )
        table.columns = table.columns.str.strip()
    return table


def load_dataset(dataset: str):
    train_path, test_path = data_files(dataset)
    training = load_table(train_path, dataset)
    testing = load_table(test_path, dataset)

    print(f"Training samples: {len(training):,}")
    print(f"Testing samples: {len(testing):,}")

    target = {"cic_ids2017": "Label", "unsw_nb15": "label", "nsl_kdd": "label"}[dataset]
    if target not in training or target not in testing:
        raise ValueError(f"Missing target column '{target}'")

    if dataset == "cic_ids2017":
        train_labels = (training[target].astype(str).str.strip().str.upper() != "BENIGN").astype(int)
        test_labels = (testing[target].astype(str).str.strip().str.upper() != "BENIGN").astype(int)
    elif dataset == "unsw_nb15":
        train_labels = pd.to_numeric(training[target], errors="raise").astype(int)
        test_labels = pd.to_numeric(testing[target], errors="raise").astype(int)
    else:
        train_labels = (training[target].astype(str).str.strip().str.lower().str.rstrip(".") != "normal").astype(int)
        test_labels = (testing[target].astype(str).str.strip().str.lower().str.rstrip(".") != "normal").astype(int)

    # Drop identifiers and original attack labels, which should not help predict the answer.
    remove = [target]
    if dataset == "unsw_nb15":
        remove += ["id", "attack_cat"]
    if dataset == "nsl_kdd":
        remove += ["difficulty_level"]
    if dataset == "cic_ids2017":
        remove += ["Flow ID", "Source IP", "Destination IP", "Timestamp"]

    train_features = training.drop(columns=remove, errors="ignore")
    test_features = testing.drop(columns=remove, errors="ignore")
    if list(train_features.columns) != list(test_features.columns):
        raise ValueError("Training and testing feature columns differ.")

    # Replace infinite values and let the preprocessing step fill missing numbers.
    for features in (train_features, test_features):
        features.replace([np.inf, -np.inf], np.nan, inplace=True)
        for column in features.columns:
            if features[column].dtype == object:
                features[column] = features[column].replace(r"^\s*$", np.nan, regex=True)
                converted = pd.to_numeric(features[column], errors="coerce")
                if converted.notna().sum() == features[column].notna().sum():
                    features[column] = converted

    return train_features, train_labels, test_features, test_labels


def split_training(features, labels):
    """Use the same training and validation rows for every model."""
    return train_test_split(
        features, labels, test_size=VALIDATION_SIZE, random_state=SEED, stratify=labels
    )


def make_preprocessor(features: pd.DataFrame, scale_numbers: bool) -> ColumnTransformer:
    numeric = features.select_dtypes(include=np.number).columns.tolist()
    categorical = [column for column in features if column not in numeric]

    number_steps = [("fill", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale_numbers:
        number_steps.append(("scale", StandardScaler()))

    # Ignore new category values that might appear in the test set.
    category_steps = [
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("numbers", Pipeline(number_steps), numeric),
        ("categories", Pipeline(category_steps), categorical),
    ])


def model_path(dataset: str, model_name: str) -> Path:
    return MODEL_ROOT / dataset / f"{model_name}.joblib"


def save_model(path: Path, pipeline, dataset: str, model_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "dataset": dataset, "model": model_name,
                 "seed": SEED, "signature": data_signature(dataset)}, path)


def load_model(path: Path, dataset: str, model_name: str):
    saved = joblib.load(path)
    if (saved.get("dataset"), saved.get("model"), saved.get("seed"), saved.get("signature")) != (
        dataset, model_name, SEED, data_signature(dataset)
    ):
        raise ValueError(f"Saved model {path} does not match the current dataset or settings. Retrain it.")
    return saved["pipeline"]


def report_metrics(title, labels, predictions):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    print(f"{title}: accuracy={accuracy_score(labels, predictions):.4f}, "
          f"precision={precision_score(labels, predictions, zero_division=0):.4f}, "
          f"recall={recall_score(labels, predictions, zero_division=0):.4f}, "
          f"F1={f1_score(labels, predictions, zero_division=0):.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:", confusion_matrix(labels, predictions, labels=[0, 1]).tolist())
