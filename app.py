"""Local FusionIDS dashboard and upload API."""

import csv
from io import StringIO
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request

from fusionids_training.inference import (
    MAX_ROWS, MAX_UPLOAD_BYTES, InvalidLog, explain_prediction, feature_schema, predict, read_log,
)

DATASET_LABELS = {
    "cic_ids2017": "CIC-IDS2017",
    "unsw_nb15": "UNSW-NB15",
    "nsl_kdd": "NSL-KDD",
}
METHOD_LABELS = {
    "gated": "Gated ensemble",
    "stacking": "Stacking",
    "weighted": "Weighted voting",
    "soft": "Soft voting",
    "hard": "Hard voting",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 1024**2


@app.get("/")
def dashboard():
    return render_template(
        "index.html", datasets=DATASET_LABELS, methods=METHOD_LABELS,
        max_bytes=MAX_UPLOAD_BYTES, max_rows=MAX_ROWS,
    )


@app.errorhandler(413)
def oversized_upload(_error):
    return jsonify(error="Choose a file that is 10 MB or smaller."), 413


@app.get("/schema/<dataset>.csv")
def schema_template(dataset):
    if dataset not in DATASET_LABELS:
        abort(404)
    try:
        columns, _ = feature_schema(dataset)
    except Exception:
        app.logger.exception("Unable to load schema for %s", dataset)
        return jsonify(error="The saved model schema could not be loaded. Check the server log."), 503
    output = StringIO()
    csv.writer(output).writerow(columns)
    return Response(output.getvalue(), mimetype="text/csv", headers={
        "Content-Disposition": f'attachment; filename="{dataset}_template.csv"',
    })


def read_upload(dataset, method):
    if dataset not in DATASET_LABELS or method not in METHOD_LABELS:
        raise InvalidLog("Select a supported dataset format and ensemble method.")

    upload = request.files.get("traffic_log")
    if not upload or not upload.filename:
        raise InvalidLog("Choose a traffic log to analyze.")
    suffix = Path(upload.filename).suffix.lower()
    if suffix != ".csv" and not (dataset == "nsl_kdd" and suffix == ".txt"):
        raise InvalidLog("Choose a CSV file. NSL-KDD also accepts headerless TXT files.")
    return read_log(upload, dataset, suffix)


@app.post("/analyze")
def analyze():
    dataset = request.form.get("dataset")
    method = request.form.get("method")
    try:
        features, uploaded_columns, uploaded_records = read_upload(dataset, method)
        scores, intrusion, model_scores = predict(dataset, method, features)
    except InvalidLog as error:
        return jsonify(error=str(error)), 400
    except Exception:
        app.logger.exception("Inference failed for %s with %s", dataset, method)
        return jsonify(error="The ensemble could not complete analysis. Check the server log for details."), 503

    rows = [
        {"record": index, "intrusion": bool(flagged), "score": float(score), "models": models.tolist()}
        for index, (score, flagged, models) in enumerate(zip(scores, intrusion, model_scores), start=1)
    ]
    response = jsonify(
        dataset=DATASET_LABELS[dataset], method=METHOD_LABELS[method],
        score_label="Intrusion vote share" if method == "hard" else "Intrusion score",
        total=len(rows), flagged=int(intrusion.sum()), rows=rows,
        uploaded={"columns": uploaded_columns, "records": uploaded_records},
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/explain")
def explain():
    dataset = request.form.get("dataset")
    method = request.form.get("method")
    try:
        features, _, _ = read_upload(dataset, method)
        if len(features) != 1:
            raise InvalidLog("Send one traffic record to explain its prediction.")
        contributors = explain_prediction(dataset, method, features)
    except InvalidLog as error:
        return jsonify(error=str(error)), 400
    except Exception:
        app.logger.exception("Explanation failed for %s with %s", dataset, method)
        return jsonify(error="The prediction could not be explained. Check the server log for details."), 503

    response = jsonify(contributors=contributors)
    response.headers["Cache-Control"] = "no-store"
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
