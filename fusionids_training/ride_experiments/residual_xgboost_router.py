"""Route UNSW-NB15 predictions to a residual XGBoost expert when it may help."""
from functools import partial

from future_improvement_router import compare_router
from residual_xgboost import DATASET, corrected_probabilities, fit_residual_pair
from common import load_dataset, split_training


def main() -> None:
    features, labels, _, _ = load_dataset(DATASET)
    train_features, validation_features, train_labels, validation_labels = split_training(features, labels)
    baseline, residual_expert = fit_residual_pair(train_features, train_labels)
    apply_correction = partial(corrected_probabilities, residual_expert)
    compare_router(baseline, apply_correction, validation_features, validation_labels,
                   "Always applying the correction")


if __name__ == "__main__":
    main()
