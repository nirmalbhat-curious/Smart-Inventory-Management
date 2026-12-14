import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_models(results):
    """Evaluate and compare trained models."""

    evaluation_results = {}

    for name, result in results.items():

        actual = result["y_test"]
        predicted = result["predictions"]

        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = np.sqrt(mse)

        # R² requires at least two test observations
        r2 = (
            r2_score(actual, predicted)
            if len(actual) >= 2
            else float("nan")
        )

        evaluation_results[name] = {
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        }

        print(f"\n{name}")
        print("-" * 30)
        print(f"MAE:  {mae:.2f}")
        print(f"MSE:  {mse:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2:   {r2:.4f}")

    return evaluation_results