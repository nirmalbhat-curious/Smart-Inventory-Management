from pathlib import Path
from prediction.visualize_results import visualize_results
from prediction.visualize_forecasts import visualize_forecasts
from prediction.generate_reports import generate_reports

from prediction.data_preprocessing import (
    load_sales_data,
    preprocess_data
)

from prediction.feature_engineering import create_features
from prediction.train_model import train_models
from prediction.evaluate_model import evaluate_models
from prediction.predict_demand import generate_predictions


def main():

    # Load synthetic test data
    # Load demonstration sales data
    BASE_DIR = Path(__file__).resolve().parent.parent
    sales_file = BASE_DIR / "shared_data" / "sales.csv"

    df = load_sales_data(sales_file)
    df = preprocess_data(df)

    # Generate features
    featured_df = create_features(df)

    # Remove rows without sufficient historical features
    training_df = featured_df.dropna(
        subset=["lag_1", "rolling_mean_3"]
    ).copy()


    # Train models
    results = train_models(training_df)

    # Evaluate models
    evaluation_results = evaluate_models(results)

    visualize_results(results, evaluation_results)
   

    # Generate future predictions
    forecast_output = BASE_DIR / "shared_data" / "predictions.csv"

    forecast_df = generate_predictions(
    df,
    results,
    forecast_days=7,
    output_file=forecast_output
)

    visualize_forecasts(forecast_df)

    generate_reports(evaluation_results, forecast_df)


if __name__ == "__main__":
    main()