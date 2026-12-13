import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


NUMERIC_FEATURES = [
    "day_of_week",
    "month",
    "lag_1",
    "lag_7",
    "rolling_mean_3",
    "rolling_mean_7"
]

CATEGORICAL_FEATURES = [
    "store_id",
    "product_id"
]


def train_models(df):
    """Train Linear Regression and Random Forest models."""

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # Remove rows without a target or valid date
    df.dropna(subset=["date", "units_sold"], inplace=True)

    # Select features and target
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = df[features]
    y = df["units_sold"]

    # Chronological train-test split
    unique_dates = sorted(df["date"].unique())

    if len(unique_dates) < 2:
        raise ValueError("Not enough dates for train-test splitting.")

    split_index = max(1, int(len(unique_dates) * 0.8))
    split_index = min(split_index, len(unique_dates) - 1)

    split_date = unique_dates[split_index]

    train_mask = df["date"] < split_date
    test_mask = df["date"] >= split_date


    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    if X_train.empty or X_test.empty:
        raise ValueError("Insufficient data for model training.")

    # Prepare numerical and categorical features
    numeric_transformer = SimpleImputer(strategy="median")

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_transformer, NUMERIC_FEATURES),
        ("categorical", categorical_transformer, CATEGORICAL_FEATURES)
    ])

    # Define models
    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42
        )
    }

    results = {}

    # Train both models
    for name, algorithm in models.items():

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", algorithm)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        results[name] = {
            "model": pipeline,
            "y_test": y_test,
            "predictions": predictions,
            "X_test": X_test
        }

        print(f"{name} trained successfully.")

    return results