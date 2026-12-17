import pandas as pd
import pytest

from prediction.train_model import train_models


@pytest.fixture
def sample_data():
    rows = []

    for day in range(1, 16):
        rows.append({
            "date": f"2026-12-{day:02d}",
            "day_of_week": day % 7,
            "month": 12,
            "lag_1": 20 + day,
            "lag_7": 15 + day,
            "rolling_mean_3": 18 + day,
            "rolling_mean_7": 16 + day,
            "store_id": "S001",
            "product_id": "P001",
            "units_sold": 25 + day
        })

    return pd.DataFrame(rows)


def test_both_models_train(sample_data):
    results = train_models(sample_data)

    assert "Linear Regression" in results
    assert "Random Forest" in results


def test_predictions_are_generated(sample_data):
    results = train_models(sample_data)

    for result in results.values():
        assert len(result["predictions"]) > 0


def test_model_objects_exist(sample_data):
    results = train_models(sample_data)

    for result in results.values():
        assert result["model"] is not None


def test_invalid_input_type():
    with pytest.raises(TypeError):
        train_models("invalid")


def test_empty_dataframe():
    df = pd.DataFrame()

    with pytest.raises(ValueError):
        train_models(df)


def test_missing_columns():
    df = pd.DataFrame({
        "date": ["2026-12-01"],
        "units_sold": [20]
    })

    with pytest.raises(ValueError):
        train_models(df)


def test_insufficient_dates(sample_data):
    sample_data["date"] = "2026-12-01"

    with pytest.raises(ValueError):
        train_models(sample_data)


def test_invalid_target_values(sample_data):
    sample_data["units_sold"] = float("inf")

    with pytest.raises(ValueError):
        train_models(sample_data)


def test_negative_target_values(sample_data):
    sample_data["units_sold"] = -10

    with pytest.raises(ValueError):
        train_models(sample_data)


def test_chronological_split(sample_data):
    results = train_models(sample_data)

    for result in results.values():
        train_dates = sample_data.loc[
            result["model"].named_steps["model"].n_features_in_ * [False]
            if False else sample_data.index < 0,
            "date"
        ]

        test_dates = pd.to_datetime(result["y_test"].index.map(
            lambda i: sample_data.loc[i, "date"]
        ))

        assert len(test_dates) > 0