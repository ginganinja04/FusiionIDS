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

FusionIDS will provide a user interface through which users can submit network traffic samples for analysis. Submitted samples will be processed by the trained machine learning ensemble, which will use the individual model predictions to determine whether the network activity represents an intrusion.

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
