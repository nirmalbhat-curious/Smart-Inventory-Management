import pandas as pd
import pytest

from prediction.data_preprocessing import preprocess_data


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "date": ["2026-12-01", "2026-12-02", "invalid"],
        "store_id": ["S001", "S001", "S001"],
        "product_id": ["P001", "P001", "P001"],
        "units_sold": [20, -5, 30],
        "selling_price": [100, 100, 100]
    })


def test_valid_rows(sample_data):
    result = preprocess_data(sample_data)

    assert len(result) == 1
    assert result.iloc[0]["units_sold"] == 20


def test_negative_quantities_removed(sample_data):
    result = preprocess_data(sample_data)

    assert (result["units_sold"] >= 0).all()


def test_invalid_dates_removed(sample_data):
    result = preprocess_data(sample_data)

    assert result["date"].notna().all()


def test_duplicates_removed():
    df = pd.DataFrame({
        "date": ["2026-12-01", "2026-12-01"],
        "store_id": ["S001", "S001"],
        "product_id": ["P001", "P001"],
        "units_sold": [20, 25],
        "selling_price": [100, 100]
    })

    result = preprocess_data(df)

    assert len(result) == 1


def test_missing_values_removed():
    df = pd.DataFrame({
        "date": ["2026-12-01", "2026-12-02"],
        "store_id": ["S001", "S001"],
        "product_id": ["P001", None],
        "units_sold": [20, 30],
        "selling_price": [100, 100]
    })

    result = preprocess_data(df)

    assert len(result) == 1


def test_missing_selling_price_allowed():
    df = pd.DataFrame({
        "date": ["2026-12-01"],
        "store_id": ["S001"],
        "product_id": ["P001"],
        "units_sold": [20],
        "selling_price": [None]
    })

    result = preprocess_data(df)

    assert len(result) == 1
    assert pd.isna(result.iloc[0]["selling_price"])


def test_empty_dataframe():
    df = pd.DataFrame(columns=[
        "date", "store_id", "product_id",
        "units_sold", "selling_price"
    ])

    with pytest.raises(ValueError):
        preprocess_data(df)


def test_invalid_input_type():
    with pytest.raises(TypeError):
        preprocess_data("invalid")


def test_missing_columns():
    df = pd.DataFrame({
        "date": ["2026-12-01"],
        "store_id": ["S001"]
    })

    with pytest.raises(ValueError):
        preprocess_data(df)


def test_infinite_values_removed():
    df = pd.DataFrame({
        "date": ["2026-12-01", "2026-12-02"],
        "store_id": ["S001", "S001"],
        "product_id": ["P001", "P002"],
        "units_sold": [20, float("inf")],
        "selling_price": [100, 100]
    })

    result = preprocess_data(df)

    assert len(result) == 1