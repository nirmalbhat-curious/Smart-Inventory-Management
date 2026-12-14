import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SALES_FILE = BASE_DIR / "shared_data" / "sales.csv"

COLUMNS = [
    "date",
    "store_id",
    "product_id",
    "units_sold",
    "selling_price"
]

VALID_STORES = ["S001", "S002", "S003"]


def load_sales():
    """Load sales records from the CSV file."""
    return pd.read_csv(SALES_FILE)


def record_sale(date, store_id, product_id, units_sold, selling_price):
    """Record a sale and combine it with any sale for the same day,
    store and product.
    """

    if store_id not in VALID_STORES:
        raise ValueError("Invalid store ID.")

    if not product_id:
        raise ValueError("Product ID cannot be empty.")

    if not isinstance(units_sold, int) or units_sold <= 0:
        raise ValueError("Units sold must be a positive integer.")

    if selling_price <= 0:
        raise ValueError("Selling price must be positive.")

    try:
        date = pd.to_datetime(date).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        raise ValueError("Invalid date.")

    sales = load_sales()

    new_sale = pd.DataFrame([{
        "date": date,
        "store_id": store_id,
        "product_id": product_id,
        "units_sold": units_sold,
        "selling_price": selling_price
    }])

    sales = pd.concat([sales, new_sale], ignore_index=True)

    # Calculate revenue before combining records.
    sales["revenue"] = sales["units_sold"] * sales["selling_price"]

    # Combine sales with the same date, store and product.
    sales = sales.groupby(
        ["date", "store_id", "product_id"],
        as_index=False
    ).agg({
        "units_sold": "sum",
        "revenue": "sum"
    })

    # Calculate weighted average selling price.
    sales["selling_price"] = (
        sales["revenue"] / sales["units_sold"]
    )

    sales = sales[COLUMNS]

    sales.to_csv(SALES_FILE, index=False)


def view_sales_history():
    """Return the complete sales history."""
    return load_sales()


def analyse_sales_by_product(product_id):
    """Return sales information for a particular product."""
    sales = load_sales()

    return sales[sales["product_id"] == product_id]


def analyse_sales_by_store(store_id):
    """Return sales information for a particular store."""
    if store_id not in VALID_STORES:
        raise ValueError("Invalid store ID.")

    sales = load_sales()

    return sales[sales["store_id"] == store_id]


def calculate_total_revenue():
    """Calculate total revenue from all sales."""
    sales = load_sales()

    return (
        sales["units_sold"] * sales["selling_price"]
    ).sum()


def generate_sales_summary():
    """Generate basic sales statistics."""
    sales = load_sales()

    total_units = sales["units_sold"].sum()

    total_revenue = (
        sales["units_sold"] * sales["selling_price"]
    ).sum()

    return {
        "total_transactions": len(sales),
        "total_units_sold": total_units,
        "total_revenue": total_revenue,
        "unique_products": sales["product_id"].nunique(),
        "stores_involved": sales["store_id"].nunique()
    }