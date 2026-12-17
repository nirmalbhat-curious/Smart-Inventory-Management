import pandas as pd
from pathlib import Path


# Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent
SALES_FILE = BASE_DIR / "shared_data" / "sales.csv"


def load_sales_data(file_path=None):
    path = Path(file_path) if file_path else SALES_FILE

    if not path.exists():
        raise FileNotFoundError(f"Sales file not found: {path}")

    df = pd.read_csv(path)

    required_columns = [
        "date",
        "store_id",
        "product_id",
        "units_sold",
        "selling_price"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    return df


def preprocess_data(df):
    """Clean and prepare sales data."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    df = df.copy()

    if df.empty:
        raise ValueError("Sales dataset is empty.")

    required_columns = [
        "date",
        "store_id",
        "product_id",
        "units_sold",
        "selling_price"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Convert date column
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Convert numerical columns
    df["units_sold"] = pd.to_numeric(
        df["units_sold"], errors="coerce"
    )

    df["selling_price"] = pd.to_numeric(
        df["selling_price"], errors="coerce"
    )

    # Remove missing essential information
    df.dropna(
        subset=["date", "store_id", "product_id", "units_sold"],
        inplace=True
    )

    # Remove empty store and product IDs
    df = df[
        (df["store_id"].astype(str).str.strip() != "") &
        (df["product_id"].astype(str).str.strip() != "")
    ]

    # Remove infinite numerical values
    df = df[
        df["units_sold"].apply(lambda x: pd.notna(x) and abs(x) != float("inf"))
    ]

    df = df[
        df["selling_price"].isna() |
        df["selling_price"].apply(lambda x: abs(x) != float("inf"))
    ]

    # Remove duplicate records
    df.drop_duplicates(
        subset=["date", "store_id", "product_id"],
        inplace=True
    )

    # Remove invalid sales quantities and prices
    df = df[df["units_sold"] >= 0]
    df = df[df["selling_price"].isna() | (df["selling_price"] >= 0)]

    # Sort chronologically
    df.sort_values(
        by=["store_id", "product_id", "date"],
        inplace=True
    )

    df.reset_index(drop=True, inplace=True)

    if df.empty:
        raise ValueError(
            "No valid sales records available after preprocessing."
        )

    return df