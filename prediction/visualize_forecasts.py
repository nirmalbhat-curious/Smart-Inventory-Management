import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FORECAST_DIR = BASE_DIR / "visualisations" / "demand_forecasting"


def visualize_forecasts(predictions):

    FORECAST_DIR.mkdir(parents=True, exist_ok=True)

    predictions = predictions.copy()
    predictions["forecast_date"] = pd.to_datetime(
        predictions["forecast_date"]
    )

    # 1. Store-wise Demand
    store_demand = (
        predictions.groupby("store_id")["predicted_units"]
        .sum()
    )

    plt.figure(figsize=(8, 5))
    store_demand.plot(kind="bar")

    plt.title("Total Predicted Demand by Store")
    plt.xlabel("Store")
    plt.ylabel("Predicted Units")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(FORECAST_DIR / "store_demand.png", dpi=300)
    plt.close()

    # 2. Product-wise Demand
    product_demand = (
        predictions.groupby("product_id")["predicted_units"]
        .sum()
    )

    plt.figure(figsize=(8, 5))
    product_demand.plot(kind="bar")

    plt.title("Total Predicted Demand by Product")
    plt.xlabel("Product")
    plt.ylabel("Predicted Units")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(FORECAST_DIR / "product_demand.png", dpi=300)
    plt.close()

    # 3. Daily Demand Trends by Store
    daily_store_demand = (
        predictions.groupby(["forecast_date", "store_id"])
        ["predicted_units"].sum()
        .unstack()
    )

    plt.figure(figsize=(10, 6))

    for store in daily_store_demand.columns:
        plt.plot(
            daily_store_demand.index,
            daily_store_demand[store],
            marker="o",
            label=store
        )

    plt.title("Daily Predicted Demand Across Stores")
    plt.xlabel("Forecast Date")
    plt.ylabel("Predicted Units")
    plt.xticks(rotation=45)
    plt.legend(title="Store")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(FORECAST_DIR / "daily_store_demand.png", dpi=300)
    plt.close()

    print(f"\nDemand forecasting graphs saved in: {FORECAST_DIR}")