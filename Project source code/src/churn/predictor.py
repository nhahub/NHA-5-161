
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd


# Resolve the project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "churn"
    / "customer_churn_model.pkl"
)


@lru_cache(maxsize=1)
def load_churn_model():
    """Load the saved churn model package once."""
    package = joblib.load(MODEL_PATH)
    return package


def predict_customer_churn(customer_data):
    """
    Predict customer churn probability and classification.

    Parameters
    ----------
    customer_data : dict
        Customer features required by the model.

    Returns
    -------
    dict
        Churn probability, predicted class, and label.
    """

    # Load saved package
    package = load_churn_model()

    model = package["model"]
    features = package["features"]
    threshold = package["threshold"]
    log_features = package["log_features"]

    # Validate required features
    missing_features = [
        feature for feature in features
        if feature not in customer_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Arrange input features in the correct order
    input_df = pd.DataFrame(
        [[customer_data[feature] for feature in features]],
        columns=features
    )

    # Ensure all inputs are numeric
    input_df = input_df.astype(float)

    if not np.isfinite(input_df.to_numpy()).all():
        raise ValueError("Input features must be finite numbers.")

    # Check nonnegative values before logarithmic transformation
    if (input_df[log_features] < 0).any().any():
        raise ValueError(
            "Log-transformed features must be nonnegative."
        )

    # Apply log1p to the required features
    input_df[log_features] = np.log1p(
        input_df[log_features]
    )

    # Get probability of class 1 (Churn)
    churn_class_index = list(model.classes_).index(1)

    churn_probability = model.predict_proba(
        input_df
    )[0, churn_class_index]

    # Apply the saved decision threshold
    predicted_class = int(
        churn_probability >= threshold
    )

    churn_label = (
        "Churned" if predicted_class == 1
        else "Not Churned"
    )

    return {
        "churn_probability": float(churn_probability),
        "predicted_class": predicted_class,
        "churn_label": churn_label,
        "threshold": float(threshold)
    }
