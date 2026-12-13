import pandas as pd


def create_features(df):
    """Create features for demand prediction."""

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    
    df.sort_values(
        by=["store_id", "product_id", "date"],
        inplace=True
    )

    # Extract date-related features
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month

    # Group by store and product
    grouped = df.groupby(["store_id", "product_id"])["units_sold"]

    # Previous sales
    df["lag_1"] = grouped.shift(1)
    df["lag_7"] = grouped.shift(7)

    # Rolling averages using only previous sales
    df["rolling_mean_3"] = (
        df.groupby(["store_id", "product_id"])["units_sold"]
        .transform(lambda x: x.shift(1).rolling(3).mean())
    )

    df["rolling_mean_7"] = (
        df.groupby(["store_id", "product_id"])["units_sold"]
        .transform(lambda x: x.shift(1).rolling(7).mean())
    )

    return df