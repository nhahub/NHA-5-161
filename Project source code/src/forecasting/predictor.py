
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "forecasting"
    / "sales_forecasting_models.pkl"
)


@lru_cache(maxsize=1)
def load_forecasting_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Forecasting model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def forecast_sales(history, category, horizon=None):
    """
    Forecast monthly quantity for a selected category.

    Parameters
    ----------
    history : pandas.DataFrame
        Historical data containing Month, Category, Quantity.
    category : str
        Furniture, Office Supplies, or Technology.
    horizon : int, optional
        Number of months to forecast. Defaults to the saved horizon.

    Returns
    -------
    pandas.DataFrame
        Month, Category, Predicted_Quantity.
    """

    package = load_forecasting_model()

    models = package["models"]
    strategies = package["strategies"]
    features = package["features"]

    if category not in strategies:
        raise ValueError(
            f"Unsupported category: {category}. "
            f"Choose from: {list(strategies.keys())}"
        )

    if horizon is None:
        horizon = package["forecast_horizon"]

    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Horizon must be a positive integer.")

    required_columns = {"Month", "Category", "Quantity"}

    if not required_columns.issubset(history.columns):
        raise ValueError(
            f"History must contain: {required_columns}"
        )

    data = history.loc[
        history["Category"] == category,
        ["Month", "Quantity"]
    ].copy()

    if data.empty:
        raise ValueError(f"No historical data for {category}.")

    data["Month"] = pd.to_datetime(data["Month"])
    data["Quantity"] = pd.to_numeric(
        data["Quantity"], errors="coerce"
    )

    data = data.sort_values("Month").reset_index(drop=True)

    if data[["Month", "Quantity"]].isna().any().any():
        raise ValueError("History contains missing or invalid values.")

    if not np.isfinite(data["Quantity"]).all():
        raise ValueError("Quantities must be finite numbers.")

    if (data["Quantity"] < 0).any():
        raise ValueError("Quantities cannot be negative.")

    if data["Month"].duplicated().any():
        raise ValueError("History must contain one row per month.")

    if len(data) < 12:
        raise ValueError("At least 12 months of history are required.")

    expected_months = pd.date_range(
        start=data["Month"].iloc[0],
        periods=len(data),
        freq="MS"
    )

    actual_months = data["Month"].dt.to_period("M")

    if not np.array_equal(
        actual_months.to_numpy(),
        expected_months.to_period("M").to_numpy()
    ):
        raise ValueError("History must contain consecutive months.")

    quantities = data["Quantity"].astype(float).tolist()

    last_month = data["Month"].iloc[-1]
    strategy = strategies[category]

    predictions = []

    for step in range(1, horizon + 1):

        forecast_month = last_month + pd.DateOffset(months=step)

        lag_1 = quantities[-1]
        lag_2 = quantities[-2]
        lag_12 = quantities[-12]
        roll_3 = np.mean(quantities[-3:])

        feature_values = {
            "month": forecast_month.month,
            "quarter": forecast_month.quarter,
            "year": forecast_month.year,
            "lag_1": lag_1,
            "lag_2": lag_2,
            "lag_12": lag_12,
            "roll_3": roll_3
        }

        if strategy == "seasonal_naive":
            prediction = lag_12

        elif strategy in ["linear_regression", "random_forest"]:
            model = models[category]

            feature_df = pd.DataFrame(
                [[feature_values[col] for col in features]],
                columns=features
            )

            prediction = float(model.predict(feature_df)[0])

        else:
            raise ValueError(
                f"Unknown forecasting strategy: {strategy}"
            )

        prediction = max(0.0, float(prediction))

        predictions.append({
            "Month": forecast_month,
            "Category": category,
            "Predicted_Quantity": prediction
        })

        # Add prediction to history for the next forecast step
        quantities.append(prediction)

    return pd.DataFrame(predictions)
