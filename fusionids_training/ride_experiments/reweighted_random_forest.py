"""Compare baseline XGBoost with a reweighted Random Forest and their average."""
from reweighted_xgboost import main


if __name__ == "__main__":
    main("random_forest", __doc__)
