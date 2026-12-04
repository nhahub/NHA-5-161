
from pathlib import Path

import joblib
import pandas as pd


# Resolve the project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "segmentation"
    / "segmentation_model.joblib"
)


def load_segmentation_model():
    """Load the saved segmentation package."""
    package = joblib.load(MODEL_PATH)

    return package


def predict_customer_segment(customer_data):
    """
    Predict the customer cluster and its business segment.

    Parameters
    ----------
    customer_data : dict
        Customer features required by the model.

    Returns
    -------
    dict
        Predicted cluster ID and segment name.
    """

    package = load_segmentation_model()

    features = package["features"]
    pipeline = package["pipeline"]
    segment_names = package["segment_names"]

    # Convert input dictionary into a DataFrame
    input_df = pd.DataFrame(
        [customer_data],
        columns=features
    )

    # Predict cluster
    cluster_id = int(pipeline.predict(input_df)[0])

    # Map cluster ID to business name
    segment_name = segment_names[cluster_id]

    return {
        "cluster_id": cluster_id,
        "segment_name": segment_name
    }
