
from pathlib import Path
import argparse

from prediction.data_preprocessing import load_sales_data, preprocess_data
from prediction.feature_engineering import create_features
from prediction.train_model import train_models
from prediction.evaluate_model import evaluate_models
from prediction.predict_demand import generate_predictions
from prediction.visualize_results import visualize_results
from prediction.visualize_forecasts import visualize_forecasts
from prediction.generate_reports import generate_reports


def main():

    BASE_DIR = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(
        description="Run the demand forecasting pipeline."
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to sales CSV. Defaults to shared_data/sales.csv."
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save predictions. Defaults to shared_data/predictions.csv."
    )

    parser.add_argument(
        "--forecast-days",
        type=int,
        default=7,
        help="Number of days to forecast. Default: 7."
    )

    args = parser.parse_args()

    if args.forecast_days <= 0:
        parser.error("--forecast-days must be positive.")

    # Load and preprocess sales data
    input_file = args.input or BASE_DIR / "shared_data" / "sales.csv"

    df = load_sales_data(input_file)
    df = preprocess_data(df)

    print(f"\nLoaded {len(df)} valid sales records.")

    # Generate features
    featured_df = create_features(df)

    training_df = featured_df.dropna(
        subset=["lag_1", "rolling_mean_3"]
    )

    if training_df.empty:
        raise ValueError("Not enough historical data to train models.")

    # Train models
    results = train_models(training_df)

    # Evaluate models
    evaluation_results = evaluate_models(results)

    # Visualize model performance
    visualize_results(results, evaluation_results)

    # Generate future predictions
    output_file = args.output or BASE_DIR / "shared_data" / "predictions.csv"

    forecast_df = generate_predictions(
        df,
        results,
        forecast_days=args.forecast_days,
        output_file=output_file
    )

    # Visualize forecasts
    visualize_forecasts(forecast_df)

    # Generate reports
    generate_reports(evaluation_results, forecast_df)

    print("\nDemand forecasting pipeline completed successfully.")


if __name__ == "__main__":
    main()
