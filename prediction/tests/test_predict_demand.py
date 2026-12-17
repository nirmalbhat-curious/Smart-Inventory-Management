import pandas as pd
import pytest

from prediction.train_model import train_models
from prediction.predict_demand import generate_predictions


@pytest.fixture
def sample_data():
    rows = []

    for day in range(1, 21):
        rows.append({
            "date": f"2026-12-{day:02d}",
            "store_id": "S001",
            "product_id": "P001",
            "units_sold": 20 + day,
            "selling_price": 100
        })

    return pd.DataFrame(rows)


@pytest.fixture
def trained_models(sample_data):
    from prediction.feature_engineering import create_features

    featured_df = create_features(sample_data)

    training_df = featured_df.dropna(
        subset=["lag_1", "rolling_mean_3"]
    )

    return train_models(training_df)


def test_forecast_generates_requested_days(
    sample_data, trained_models, tmp_path
):
    result = generate_predictions(
        sample_data,
        trained_models,
        forecast_days=7,
        output_file=tmp_path / "predictions.csv"
    )

    assert len(result) == 7


def test_forecast_output_columns(
    sample_data, trained_models, tmp_path
):
    result = generate_predictions(
        sample_data,
        trained_models,
        output_file=tmp_path / "predictions.csv"
    )

    expected = [
        "forecast_date",
        "store_id",
        "product_id",
        "predicted_units"
    ]

    assert list(result.columns) == expected


def test_predictions_are_non_negative(
    sample_data, trained_models, tmp_path
):
    result = generate_predictions(
        sample_data,
        trained_models,
        output_file=tmp_path / "predictions.csv"
    )

    assert (result["predicted_units"] >= 0).all()


def test_csv_is_created(
    sample_data, trained_models, tmp_path
):
    output = tmp_path / "predictions.csv"

    generate_predictions(
        sample_data,
        trained_models,
        output_file=output
    )

    assert output.exists()

    saved = pd.read_csv(output)

    assert len(saved) == 7


def test_invalid_input_type():
    with pytest.raises(TypeError):
        generate_predictions("invalid", {})


def test_empty_results(sample_data):
    with pytest.raises(ValueError):
        generate_predictions(sample_data, {})


def test_invalid_forecast_days(sample_data, trained_models):
    with pytest.raises(ValueError):
        generate_predictions(
            sample_data,
            trained_models,
            forecast_days=0
        )


def test_negative_forecast_days(sample_data, trained_models):
    with pytest.raises(ValueError):
        generate_predictions(
            sample_data,
            trained_models,
            forecast_days=-5
        )


def test_empty_dataframe(trained_models):
    df = pd.DataFrame(columns=[
        "date", "store_id", "product_id", "units_sold"
    ])

    with pytest.raises(ValueError):
        generate_predictions(df, trained_models)


def test_missing_columns(sample_data, trained_models):
    df = sample_data.drop(columns=["product_id"])

    with pytest.raises(ValueError):
        generate_predictions(df, trained_models)


def test_invalid_sales_data(sample_data, trained_models):
    sample_data["units_sold"] = -10

    with pytest.raises(ValueError):
        generate_predictions(sample_data, trained_models)


def test_multiple_store_product_combinations(
    sample_data, trained_models, tmp_path
):
    second = sample_data.copy()
    second["store_id"] = "S002"
    second["product_id"] = "P002"

    combined = pd.concat(
        [sample_data, second],
        ignore_index=True
    )

    result = generate_predictions(
        combined,
        trained_models,
        forecast_days=7,
        output_file=tmp_path / "predictions.csv"
    )

    assert len(result) == 14
    assert result["store_id"].nunique() == 2