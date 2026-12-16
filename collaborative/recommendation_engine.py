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

def validate_data(products, inventory, sales, predictions):
    """Validate all input datasets."""

    required_columns = {
        "products": [
            "product_id", "product_name", "category",
            "unit_price", "reorder_level"
        ],
        "inventory": [
            "store_id", "product_id", "quantity"
        ],
        "sales": [
            "date", "store_id", "product_id",
            "units_sold", "selling_price"
        ],
        "predictions": [
            "forecast_date", "store_id",
            "product_id", "predicted_units"
        ]
    }

    datasets = {
        "products": products,
        "inventory": inventory,
        "sales": sales,
        "predictions": predictions
    }

    # Check required columns.
    for name, df in datasets.items():
        missing = set(required_columns[name]) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name}.csv is missing columns: {sorted(missing)}"
            )

    # Check empty datasets.
    if products.empty:
        raise ValueError("Product data is empty.")

    if inventory.empty:
        raise ValueError("Inventory data is empty.")

    if predictions.empty:
        raise ValueError("Prediction data is empty.")

    # Check duplicate entries.
    if products["product_id"].duplicated().any():
        raise ValueError("Duplicate product IDs found.")

    if inventory.duplicated(
        subset=["store_id", "product_id"]
    ).any():
        raise ValueError("Duplicate inventory entries found.")

    # Check product IDs.
    valid_products = set(products["product_id"])

    if not set(inventory["product_id"]).issubset(valid_products):
        raise ValueError("Unknown product IDs in inventory.")

    if not set(predictions["product_id"]).issubset(valid_products):
        raise ValueError("Unknown product IDs in predictions.")

    if not set(sales["product_id"]).issubset(valid_products):
        raise ValueError("Unknown product IDs in sales.")

    # Check store IDs.
    for name in ["inventory", "predictions", "sales"]:
        if not datasets[name]["store_id"].isin(STORES).all():
            raise ValueError(f"Unknown store IDs in {name}.csv.")

    # Check numerical values.
    numeric_checks = {
        "inventory": ["quantity"],
        "predictions": ["predicted_units"],
        "products": ["unit_price", "reorder_level"],
        "sales": ["units_sold", "selling_price"]
    }

    for name, columns in numeric_checks.items():
        for column in columns:
            values = pd.to_numeric(
                datasets[name][column], errors="coerce"
            )

            if values.isna().any():
                raise ValueError(
                    f"Invalid numerical values in {name}.{column}."
                )

            if not values.map(math.isfinite).all():
                raise ValueError(
                    f"Non-finite values in {name}.{column}."
                )

            if (values < 0).any():
                raise ValueError(
                    f"Negative values in {name}.{column}."
                )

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

    validate_data(products, inventory, sales, predictions)

    # Ensure every store-product combination has a prediction.
    expected_pairs = pd.MultiIndex.from_product(
        [STORES, products["product_id"]]
    )

    actual_pairs = pd.MultiIndex.from_frame(
        predictions[["store_id", "product_id"]].drop_duplicates()
    )

    missing_pairs = expected_pairs.difference(actual_pairs)

    if len(missing_pairs) > 0:
        raise ValueError(
            f"Missing predictions for store-product combinations: "
            f"{list(missing_pairs)}"
        )

    # Calculate total predicted demand for each store and product.
    demand = predictions.groupby(
        ["store_id", "product_id"],
        as_index=False
    )["predicted_units"].sum()

    demand.rename(
        columns={"predicted_units": "predicted_demand"},
        inplace=True
    )

    # Create every possible store-product combination.
    store_products = pd.MultiIndex.from_product(
        [STORES, products["product_id"]],
        names=["store_id", "product_id"]
    ).to_frame(index=False)

    # Attach inventory information.
    data = store_products.merge(
        inventory,
        on=["store_id", "product_id"],
        how="left"
    )

    # Missing inventory means zero available stock.
    data["quantity"] = data["quantity"].fillna(0)

    # Attach product information.
    data = data.merge(
        products,
        on="product_id",
        how="left"
    )

    # Attach predicted demand.
    data = data.merge(
        demand,
        on=["store_id", "product_id"],
        how="left"
    )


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

        # Prioritise stores with the largest shortages.
        receivers = receivers.sort_values(
            by=["shortage", "store_id"],
            ascending=[False, True]
        )

        # Prioritise donors with the largest surplus.
        donors = donors.sort_values(
            by=["surplus", "store_id"],
            ascending=[False, True]
        )

        # Allocate available surplus without compromising
        # the source store's predicted demand or safety buffer.
        transfers = {}
        outgoing_transfers = {}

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

                    outgoing_transfers.setdefault(
                        donor_store, []
                    ).append(
                        (receiver["store_id"], transfer_quantity)
                    )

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

            sent = outgoing_transfers.get(store_id, [])

            if sent:
                for destination, quantity in sent:
                    reasons.append(
                        f"Transfer {quantity} units to {destination}"
                    )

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
                if current_stock > row["target_stock"] and not sent:
                    reasons.append(
                        f"Stock is sufficient; {int(current_stock - row['target_stock'])} "
                        "units retained as surplus"
                    )

                elif current_stock == row["target_stock"]:
                    reasons.append(
                        "Stock exactly meets predicted demand and safety requirements"
                    )

                else:
                    reasons.append(
                        "Stock is sufficient for current projected requirements"
                    )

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