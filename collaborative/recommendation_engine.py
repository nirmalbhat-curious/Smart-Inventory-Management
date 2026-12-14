import pandas as pd
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "shared_data"

PRODUCTS_FILE = DATA_DIR / "products.csv"
INVENTORY_FILE = DATA_DIR / "inventory.csv"
SALES_FILE = DATA_DIR / "sales.csv"
PREDICTIONS_FILE = DATA_DIR / "predictions.csv"
RECOMMENDATIONS_FILE = DATA_DIR / "recommendations.csv"

STORES = ["S001", "S002", "S003"]

OUTPUT_COLUMNS = [
    "store_id",
    "product_id",
    "current_stock",
    "predicted_demand",
    "recommended_order_quantity",
    "reason"
]


def load_data():
    """Load all four input datasets."""

    products = pd.read_csv(PRODUCTS_FILE)
    inventory = pd.read_csv(INVENTORY_FILE)
    sales = pd.read_csv(SALES_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)

    return products, inventory, sales, predictions


def compare_store_stock(inventory):
    """Compare stock availability across the three stores."""

    comparison = inventory.pivot_table(
        index="product_id",
        columns="store_id",
        values="quantity",
        aggfunc="sum",
        fill_value=0
    )

    return comparison.reindex(columns=STORES, fill_value=0)


def generate_recommendations():
    """Analyse stock and generate restocking recommendations."""

    products, inventory, sales, predictions = load_data()

    # Check whether input data contains required columns.
    if inventory.empty or products.empty:
        raise ValueError("Product or inventory data is empty.")

    if predictions.empty:
        raise ValueError("Prediction data is empty.")

    # Validate numerical values.
    if (inventory["quantity"] < 0).any():
        raise ValueError("Inventory cannot contain negative quantities.")

    if (predictions["predicted_units"] < 0).any():
        raise ValueError("Predicted demand cannot be negative.")

    # Calculate total predicted demand for each store and product.
    demand = predictions.groupby(
        ["store_id", "product_id"],
        as_index=False
    )["predicted_units"].sum()

    demand.rename(
        columns={"predicted_units": "predicted_demand"},
        inplace=True
    )

    # Combine product, inventory and prediction information.
    data = inventory.merge(products, on="product_id", how="left")

    data = data.merge(
        demand,
        on=["store_id", "product_id"],
        how="left"
    )

    data["predicted_demand"] = data["predicted_demand"].fillna(0)

    # Safety buffer is based on the product's reorder level.
    data["target_stock"] = (
        data["predicted_demand"] + data["reorder_level"]
    )

    # Calculate excess stock and shortage.
    data["surplus"] = (
        data["quantity"] - data["target_stock"]
    ).clip(lower=0)

    data["shortage"] = (
        data["target_stock"] - data["quantity"]
    ).clip(lower=0)

    # Store recommendations separately for each product.
    results = []

    for product_id in products["product_id"].unique():

        product_data = data[
            data["product_id"] == product_id
        ].copy()

        # Identify stores with excess stock.
        donors = product_data[
            product_data["surplus"] > 0
        ].copy()

        # Identify stores that need additional stock.
        receivers = product_data[
            product_data["shortage"] > 0
        ].copy()

        # Allocate available surplus without compromising
        # the source store's predicted demand or safety buffer.
        transfers = {}

        for _, receiver in receivers.iterrows():

            remaining_shortage = receiver["shortage"]

            for donor_index in donors.index:

                available = donors.loc[donor_index, "surplus"]

                if available <= 0:
                    continue

                transfer_quantity = min(
                    remaining_shortage,
                    available
                )

                if transfer_quantity > 0:
                    donor_store = donors.loc[
                        donor_index, "store_id"
                    ]

                    transfers.setdefault(
                        receiver["store_id"], []
                    ).append((donor_store, transfer_quantity))

                    donors.loc[
                        donor_index, "surplus"
                    ] -= transfer_quantity

                    remaining_shortage -= transfer_quantity

                if remaining_shortage <= 0:
                    break

        # Generate one recommendation for every store-product pair.
        for _, row in product_data.iterrows():

            store_id = row["store_id"]
            current_stock = row["quantity"]
            predicted_demand = row["predicted_demand"]
            shortage = row["shortage"]

            received = transfers.get(store_id, [])

            transferred_quantity = sum(
                quantity for _, quantity in received
            )

            order_quantity = max(
                0,
                math.ceil(shortage - transferred_quantity)
            )

            reasons = []

            if received:
                for source, quantity in received:
                    reasons.append(
                        f"Transfer {quantity} units from {source}"
                    )

            if order_quantity > 0:
                reasons.append(
                    f"Order {order_quantity} additional units"
                )

            remaining_surplus = donors[
                donors["store_id"] == store_id
            ]["surplus"].sum()

            if remaining_surplus > 0:
                reasons.append(
                    f"{int(remaining_surplus)} units available "
                    "as transferable surplus"
                )

            if not reasons:
                if current_stock > row["target_stock"]:
                    reasons.append("Stock is sufficient; surplus retained")
                else:
                    reasons.append("Stock is sufficient for predicted demand")

            results.append({
                "store_id": store_id,
                "product_id": product_id,
                "current_stock": current_stock,
                "predicted_demand": predicted_demand,
                "recommended_order_quantity": order_quantity,
                "reason": "; ".join(reasons)
            })

    recommendations = pd.DataFrame(
        results,
        columns=OUTPUT_COLUMNS
    )

    return recommendations


def export_recommendations():
    """Generate and export recommendations to CSV."""

    recommendations = generate_recommendations()

    recommendations.to_csv(
        RECOMMENDATIONS_FILE,
        index=False
    )

    return recommendations


if __name__ == "__main__":

    result = export_recommendations()

    print("\nInventory Recommendations:\n")
    print(result.to_string(index=False))

    print("\nRecommendations exported successfully!")