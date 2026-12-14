import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "visualisations" / "model_evaluation"


def visualize_results(results, evaluation_results):

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Actual vs Predicted Sales
    for name, result in results.items():

        actual = result["y_test"]
        predicted = result["predictions"]

        plt.figure(figsize=(9, 6))

        plt.scatter(
            actual,
            predicted,
            alpha=0.6,
            label="Predictions"
        )

        minimum = min(actual.min(), predicted.min())
        maximum = max(actual.max(), predicted.max())

        plt.plot(
            [minimum, maximum],
            [minimum, maximum],
            linestyle="--",
            label="Perfect Prediction"
        )

        plt.xlabel("Actual Sales (Units)")
        plt.ylabel("Predicted Sales (Units)")
        plt.title(f"Actual vs Predicted Sales\n{name}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        filename = name.lower().replace(" ", "_")

        plt.savefig(
            EVALUATION_DIR / f"actual_vs_predicted_{filename}.png",
            dpi=300
        )

        plt.close()

    # 2. MAE Comparison
    models = list(evaluation_results.keys())

    mae_values = [
        evaluation_results[name]["MAE"]
        for name in models
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(models, mae_values)

    plt.ylabel("Mean Absolute Error (Units)")
    plt.title("Model Performance Comparison - MAE")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        EVALUATION_DIR / "mae_comparison.png",
        dpi=300
    )

    plt.close()

    # 3. RMSE Comparison
    rmse_values = [
        evaluation_results[name]["RMSE"]
        for name in models
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(models, rmse_values)

    plt.ylabel("Root Mean Squared Error (Units)")
    plt.title("Model Performance Comparison - RMSE")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        EVALUATION_DIR / "rmse_comparison.png",
        dpi=300
    )

    plt.close()

    # 4. R2 Comparison
    r2_values = [
        evaluation_results[name]["R2"]
        for name in models
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(models, r2_values)

    plt.ylabel("R² Score")
    plt.title("Model Performance Comparison - R²")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        EVALUATION_DIR / "r2_comparison.png",
        dpi=300
    )

    plt.close()

    print(f"\nModel evaluation graphs saved in: {EVALUATION_DIR}")