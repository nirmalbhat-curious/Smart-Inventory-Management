import pandas as pd
import numpy as np
from prediction.feature_engineering import create_features

from pathlib import Path
from sklearn.base import clone


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = BASE_DIR / "shared_data" / "predictions.csv"


FEATURES = [
    "day_of_week",
    "month",
    "lag_1",
    "lag_7",
    "rolling_mean_3",
    "rolling_mean_7",
    "store_id",
    "product_id"
]


def generate_predictions(df, results, forecast_days=7, output_file=None):
    """Generate future demand predictions for every store and product."""

    if not results:
        raise ValueError("No trained models available.")

    if isinstance(forecast_days, bool) or not isinstance(forecast_days, int) or forecast_days <= 0:
        raise ValueError("forecast_days must be a positive integer.")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Select the model with the lowest MAE
    best_name = min(
        results,
        key=lambda name: np.mean(
            np.abs(
                results[name]["y_test"] -
                results[name]["predictions"]
            )
        )
    )

    print(f"\nSelected model: {best_name}")

    # Refit the selected model using all available historical data
    best_model = clone(results[best_name]["model"])

    featured_df = create_features(df)
    featured_df = featured_df.dropna(
        subset=["lag_1", "rolling_mean_3"]
    )

    X = featured_df[FEATURES]
    y = featured_df["units_sold"]

    best_model.fit(X, y)

    predictions = []

    # Process each store-product combination separately
    for (store, product), group in df.groupby(
        ["store_id", "product_id"]
    ):

        group = group.sort_values("date")

        history = group["units_sold"].tolist()
        last_date = group["date"].max()

        for day in range(1, forecast_days + 1):

            forecast_date = last_date + pd.Timedelta(days=day)

            # Create features from historical and predicted sales
            row = {
                "day_of_week": forecast_date.dayofweek,
                "month": forecast_date.month,
                "lag_1": history[-1],
                "lag_7": history[-7] if len(history) >= 7 else np.nan,
                "rolling_mean_3": (
                    np.mean(history[-3:])
                    if len(history) >= 3 else np.nan
                ),
                "rolling_mean_7": (
                    np.mean(history[-7:])
                    if len(history) >= 7 else np.nan
                ),
                "store_id": store,
                "product_id": product
            }

            input_data = pd.DataFrame([row], columns=FEATURES)

            predicted_units = best_model.predict(input_data)[0]

            # Demand cannot be negative
            predicted_units = max(0, round(predicted_units))

            predictions.append({
                "forecast_date": forecast_date.strftime("%Y-%m-%d"),
                "store_id": store,
                "product_id": product,
                "predicted_units": predicted_units
            })

            # Use today's prediction for the next day's forecast
            history.append(predicted_units)

    # Save predictions
    output_df = pd.DataFrame(predictions)

    save_path = Path(output_file) if output_file else OUTPUT_FILE

    save_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(save_path, index=False)

    print(f"\nPredictions saved to: {save_path}")
    print(output_df)

    return output_df