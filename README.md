# FusionIDS

FusionIDS is a machine learning cenetered network intrusion detection system developed as part of the CSE 5695 final project. The project explores whether combining multiple machine learning techniques can provide reliable detection of malicious network activity across different network intrusion datasets.

## Overview

FusionIDS uses an ensemble of machine learning models to classify network activity as benign or malicious. Rather than relying on a single machine learning approach, the system combines predictions from models with different learning strategies to produce a final intrusion prediction.

The ensemble will consist of:

- **Multi-Layer Perceptron (MLP)** – Neural network-based classification
- **Random Forest** – Bagged decision tree classification
- **XGBoost** – Gradient-boosted decision tree classification
- **Logistic Regression** – Linear classification

Multiple ensemble and prediction-fusion strategies may be evaluated to determine how the outputs of these models can best be combined.

## Datasets

The project will use tabular network intrusion data from several established intrusion detection datasets:

- **CIC-IDS2017**
- **UNSW-NB15**
- **NSL-KDD**

Smaller representative subsets of CIC-IDS2017 and UNSW-NB15 will be used to keep model training and experimentation computationally manageable. Due to its smaller size, the full NSL-KDD dataset may be used.

Using multiple datasets will allow the system to be evaluated across different network environments, traffic distributions, and attack scenarios.

## Application

The FusionIDS dashboard accepts network traffic records and classifies each record as benign or an intrusion using the saved models.

From the repository root, create a virtual environment and run the app:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt "scikit-learn==1.9.1"
python app.py
```

Open [the local dashboard](http://127.0.0.1:5000). The checked-in model files were saved with scikit-learn 1.9.1. The dashboard uses these files directly and can run without the training datasets.

1. Select the schema that matches your log: CIC-IDS2017, UNSW-NB15, or NSL-KDD. Use **Download CSV template** to get the expected feature headers.
2. Upload a UTF-8, comma-separated CSV with those headers, or a headerless NSL-KDD `.txt` export in the standard column order. Each upload can contain up to 10 MB and 10,000 records. The app expects precomputed flow features. Convert packet captures to the selected feature schema before uploading.
3. Choose an ensemble method and run the analysis. **Record inspection** opens on the first record and shows the prediction gauge, traffic metrics, individual model scores, and up to five feature contributions. The gauge shows the ensemble score for an intrusion verdict or one minus that score for a benign verdict. Hard voting shows the fraction of models voting for the verdict.
4. Use the record controls or select a record in **Detection log** to update the widgets. Matched traffic metrics show their contribution alongside the recorded value. Expand **Uploaded fields** to inspect the original record. **Export CSV** downloads every prediction, including rows outside the current filter.

The explanation replaces one feature at a time with the training median for numeric features or the most frequent training value for categorical features. It reports the score change as a signed percentage of the full scale. Positive effects indicate that the record's value raised the score relative to its reference. Effects can overlap when features interact. Hard voting shows the change in the share of intrusion votes.

The [sample uploads](sample_uploads/) folder contains synthetic logs for each format. Use `nsl_kdd_sample.csv` to try both verdict filters and pagination. Use `unsw_nb15_sample.csv` to compare ensemble methods, or upload `missing_columns.csv` with NSL-KDD selected to see a validation error.

The overall system will follow the general pipeline:

```text
Network Traffic Sample
         |
         v
   Preprocessing
         |
         v
+-----------------------+
|   Trained ML Models   |
|                       |
|  MLP                  |
|  Random Forest        |
|  XGBoost              |
|  Logistic Regression  |
+-----------------------+
         |
         v
   Ensemble / Fusion
         |
         v
 Benign or Intrusion
         |
         v
    User Interface
```

## Project Goals

The primary goals of FusionIDS are to:

- Develop a software system that integrates multiple machine learning approaches for network intrusion detection.
- Train and evaluate models using multiple tabular cybersecurity datasets.
- Compare individual model performance with the performance of the combined ensemble.
- Investigate different methods for fusing model predictions.
- Provide an interface that allows users to submit samples and receive intrusion predictions.
- Design the system so that additional models, datasets, and ensemble techniques can be incorporated in the future.

## Status

FusionIDS is currently under development as part of the **CSE 5695 final project**.
