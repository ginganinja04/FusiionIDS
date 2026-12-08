"""Run inference using the saved preprocessing pipelines and ensembles."""

import csv
from functools import lru_cache
from io import StringIO
import json

import joblib
import numpy as np
import pandas as pd

from .common import MODEL_ROOT, NSL_COLUMNS, SEED, model_path
from .train_ensemble import MODEL_NAMES, intrusion_probabilities

MAX_UPLOAD_BYTES = 10 * 1024**2
MAX_ROWS = 10_000


class InvalidLog(ValueError):
    """An upload error that can be shown to the user."""


@lru_cache(maxsize=3)
def ensemble_settings(dataset):
    path = MODEL_ROOT / dataset / "ensemble_settings.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    if tuple(settings["model_order"]) != MODEL_NAMES or settings["seed"] != SEED:
        raise ValueError(f"Incompatible ensemble settings for {dataset}")
    return settings


@lru_cache(maxsize=12)
def load_pipeline(dataset, name):
    settings = ensemble_settings(dataset)
    artifact = joblib.load(model_path(dataset, name))
    metadata = (artifact["dataset"], artifact["model"], artifact["seed"], artifact["signature"])
    if metadata != (dataset, name, SEED, settings["dataset_signature"]):
        raise ValueError(f"Incompatible {name} artifact for {dataset}")
    return artifact["pipeline"]


def feature_preprocessor(dataset):
    return load_pipeline(dataset, "logistic_regression").named_steps["prepare"]


def feature_schema(dataset):
    preprocessor = feature_preprocessor(dataset)
    numeric = next(columns for name, _, columns in preprocessor.transformers_ if name == "numbers")
    return preprocessor.feature_names_in_.tolist(), numeric


def read_log(upload, dataset, suffix):
    """Return model features alongside the original columns and record values."""
    data = upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise InvalidLog("Choose a file that is 10 MB or smaller.")
    if not data:
        raise InvalidLog("The selected file is empty.")
    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise InvalidLog("Save your traffic log as UTF-8 and upload it again.") from error
    if "\x00" in content:
        raise InvalidLog("Choose a plain-text, comma-separated traffic log.")

    columns, numeric = feature_schema(dataset)
    reader = csv.reader(StringIO(content, newline=""), strict=True)
    try:
        if suffix == ".txt":
            uploaded_columns = header = NSL_COLUMNS
            widths = (len(columns), len(columns) + 1, len(columns) + 2)
        else:
            uploaded_columns = next(reader, [])
            header = [name.strip() for name in uploaded_columns]
            # CIC exports can repeat this feature name. Training used pandas' .1 suffix.
            if dataset == "cic_ids2017" and header.count("Fwd Header Length") == 2:
                first = header.index("Fwd Header Length")
                second = header.index("Fwd Header Length", first + 1)
                header[second] = "Fwd Header Length.1"
            if any(not name for name in header) or len(header) != len(set(header)):
                raise InvalidLog("Use unique, non-empty column names in the CSV header.")
            widths = (len(header),)

        missing = [name for name in columns if name not in header]
        if missing:
            names = ", ".join(missing[:5])
            remaining = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
            raise InvalidLog(f"Missing required columns: {names}{remaining}. Check the selected format or download its template.")

        indices = [header.index(name) for name in columns]
        records = []
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) not in widths:
                raise InvalidLog(f"Line {reader.line_num} has {len(row)} fields. Expected {' or '.join(map(str, widths))}.")
            if len(records) == MAX_ROWS:
                raise InvalidLog(f"Split the log into files with no more than {MAX_ROWS:,} records each.")
            records.append(row)
    except csv.Error as error:
        raise InvalidLog(f"Malformed CSV near line {reader.line_num}. Check the delimiters and quotes.") from error

    if not records:
        raise InvalidLog("The log contains no traffic records.")
    feature_values = [[row[index].strip() for index in indices] for row in records]
    features = pd.DataFrame(feature_values, columns=columns, dtype=object)
    features = features.mask(features.isin(["", "NaN", "nan", "NA", "N/A"]))
    for name in numeric:
        original = features[name]
        converted = pd.to_numeric(original, errors="coerce")
        # Documented missing values and infinities are handled by the saved imputers.
        infinite = original.astype(str).str.lower().isin(["inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"])
        invalid = original.notna() & converted.isna() & ~infinite
        if invalid.any():
            record = int(np.flatnonzero(invalid.to_numpy())[0]) + 1
            raise InvalidLog(f"Record {record:,} has a non-numeric value in {name}.")
        features[name] = converted.replace([np.inf, -np.inf], np.nan).astype(float)
    empty = features.isna().all(axis=1)
    if empty.any():
        record = int(np.flatnonzero(empty.to_numpy())[0]) + 1
        raise InvalidLog(f"Record {record:,} has no feature values.")
    return features, uploaded_columns[:max(map(len, records))], records


@lru_cache(maxsize=6)
def load_meta_model(dataset, method):
    filename = "gated_ensemble" if method == "gated" else "stacking_ensemble"
    artifact = joblib.load(model_path(dataset, filename))
    if (artifact["seed"], artifact["signature"]) != (SEED, ensemble_settings(dataset)["dataset_signature"]):
        raise ValueError(f"Incompatible {filename} artifact for {dataset}")
    if method == "stacking":
        return artifact["model"]

    from .train_gated_ensemble import TrustGate

    if tuple(artifact["model_order"]) != MODEL_NAMES:
        raise ValueError(f"Incompatible gate model order for {dataset}")
    gate = TrustGate(artifact["input_count"])
    gate.load_state_dict(artifact["state_dict"])
    return gate.eval(), artifact["preprocessor"], artifact["scaler"]


def predict(dataset, method, features):
    settings = ensemble_settings(dataset)
    models = {name: load_pipeline(dataset, name) for name in MODEL_NAMES}
    probabilities = intrusion_probabilities(models, features)
    threshold = settings["classification_threshold"]
    if method == "hard":
        scores = (probabilities >= threshold).mean(axis=1)
        return scores, scores > 0.5, probabilities
    if method == "soft":
        scores = probabilities.mean(axis=1)
    elif method == "weighted":
        scores = probabilities @ np.asarray(settings["voting_weights"])
    elif method == "stacking":
        stack = load_meta_model(dataset, method)
        scores = stack.predict_proba(probabilities)[:, list(stack.classes_).index(1)]
        return scores, stack.predict(probabilities) == 1, probabilities
    elif method == "gated":
        import torch

        from .train_gated_ensemble import prepare_gate_inputs

        gate, preprocessor, scaler = load_meta_model(dataset, method)
        probabilities = probabilities.astype(np.float32)
        inputs = prepare_gate_inputs(preprocessor, scaler, features, probabilities)
        with torch.inference_mode():
            scores, _ = gate(torch.from_numpy(inputs), torch.from_numpy(probabilities))
        scores = scores.numpy()
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
    return scores, scores >= threshold, probabilities


def explain_prediction(dataset, method, record):
    """Rank changes in the ensemble score after replacing one raw feature at a time."""
    references = {}
    for _, transformer, columns in feature_preprocessor(dataset).transformers_:
        if columns:
            references.update(zip(columns, transformer.named_steps["fill"].statistics_))

    variants = pd.concat([record] * (len(references) + 1), ignore_index=True)
    for index, (feature, reference) in enumerate(references.items(), start=1):
        variants.at[index, feature] = reference

    scores, _, _ = predict(dataset, method, variants)
    changes = [
        {"feature": feature, "reference": reference, "effect": float(effect)}
        for (feature, reference), effect in zip(references.items(), scores[0] - scores[1:])
        if abs(effect) >= 0.0001
    ]
    return sorted(changes, key=lambda change: abs(change["effect"]), reverse=True)[:5]
