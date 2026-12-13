import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "visualisations" / "reports"


def generate_reports(evaluation_results, predictions):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model Evaluation Report
    metrics_df = pd.DataFrame(evaluation_results).T
    metrics_df.index.name = "Model"
    metrics_df.reset_index(inplace=True)

    metrics_df.to_csv(
        REPORT_DIR / "model_metrics.csv",
        index=False
    )

    # 2. Forecast Summary Report
    forecast_summary = (
        predictions.groupby(["store_id", "product_id"])
        ["predicted_units"]
        .agg(["sum", "mean"])
        .reset_index()
    )

    forecast_summary.rename(
        columns={
            "sum": "total_predicted_demand",
            "mean": "average_daily_demand"
        },
        inplace=True
    )

    forecast_summary.to_csv(
        REPORT_DIR / "forecast_summary.csv",
        index=False
    )

    print(f"\nReports saved in: {REPORT_DIR}")