"""Route predictions to a reweighted second XGBoost expert."""
import argparse

from future_improvement_router import DATASET, main
from common import DATASETS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=DATASET)
    arguments = parser.parse_args()
    main("xgboost", arguments.dataset)
