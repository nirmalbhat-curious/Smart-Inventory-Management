import math
import pandas as pd
from pathlib import Path
import numpy as np
from inventory import inventory_manager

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
    """Load sales records and validate the CSV structure."""

    if not SALES_FILE.exists():
        raise FileNotFoundError("Sales data file not found.")

    sales = pd.read_csv(SALES_FILE)

    missing_columns = [
        column for column in COLUMNS
        if column not in sales.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Sales CSV is missing columns: {missing_columns}"
        )

    return sales[COLUMNS]


def record_sale(date, store_id, product_id, units_sold, selling_price):
    """Record a sale and automatically update inventory."""

    # Validate store
    if store_id not in VALID_STORES:
        raise ValueError("Invalid store ID.")

    # Validate product ID
    if not isinstance(product_id, str) or not product_id.strip():
        raise ValueError("Product ID cannot be empty.")

    # Validate quantity
    if (
        not isinstance(units_sold, (int, np.integer))
        or isinstance(units_sold, bool)
        or units_sold <= 0
    ):
        raise ValueError("Units sold must be a positive integer.")

    # Validate selling price
    try:
        selling_price = float(selling_price)
    except (ValueError, TypeError):
        raise ValueError("Selling price must be a valid number.")

    if not math.isfinite(selling_price) or selling_price <= 0:
        raise ValueError("Selling price must be positive and finite.")

    # Validate date
    try:
        date = pd.to_datetime(date).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        raise ValueError("Invalid date.")

    # Check available inventory
    inventory = inventory_manager.load_inventory()

    record = (
        (inventory["store_id"] == store_id) &
        (inventory["product_id"] == product_id)
    )

    if inventory[record].shape[0] > 1:
        raise ValueError("Duplicate inventory records found.")

    available_stock = (
        inventory.loc[record, "quantity"].iloc[0]
        if record.any()
        else 0
    )

    if available_stock < units_sold:
        raise ValueError("Insufficient stock.")

    # Load existing sales
    sales = load_sales()
    original_inventory = inventory.copy()

    new_sale = pd.DataFrame([{
        "date": date,
        "store_id": store_id,
        "product_id": product_id,
        "units_sold": units_sold,
        "selling_price": selling_price
    }])

    if sales.empty:
        sales = new_sale.copy()
    else:
        sales = pd.concat([sales, new_sale], ignore_index=True)

    # Combine same-day sales
    sales["revenue"] = sales["units_sold"] * sales["selling_price"]

    sales = sales.groupby(
        ["date", "store_id", "product_id"],
        as_index=False
    ).agg({
        "units_sold": "sum",
        "revenue": "sum"
    })

    # Calculate weighted average selling price
    sales["selling_price"] = (
        sales["revenue"] / sales["units_sold"]
    )

    sales = sales[COLUMNS]

    # Deduct inventory
    inventory_manager.update_stock(
        store_id,
        product_id,
        -units_sold
    )

    # Save sales; restore inventory if saving fails
    try:
        sales.to_csv(SALES_FILE, index=False)
    except Exception:
        original_inventory.to_csv(
            inventory_manager.INVENTORY_FILE,
            index=False
        )
        raise

def view_sales_history():
    """Return the complete sales history."""
    return load_sales()

def analyse_sales_by_date(start_date, end_date):
    """Return sales records within a specified date range."""

    try:
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
    except (ValueError, TypeError):
        raise ValueError("Invalid date range.")

    if start_date > end_date:
        raise ValueError("Start date cannot be after end date.")

    sales = load_sales()

    sales["date"] = pd.to_datetime(sales["date"])

    return sales[
        (sales["date"] >= start_date) &
        (sales["date"] <= end_date)
    ]

def generate_daily_sales_summary():
    """Generate daily sales and revenue statistics."""

    sales = load_sales()

    if sales.empty:
        return pd.DataFrame(
            columns=["date", "total_units_sold", "total_revenue"]
        )

    sales = sales.copy()
    sales["date"] = pd.to_datetime(sales["date"])

    sales["revenue"] = (
        sales["units_sold"] * sales["selling_price"]
    )

    daily_summary = sales.groupby("date").agg(
        total_units_sold=("units_sold", "sum"),
        total_revenue=("revenue", "sum")
    ).reset_index()

    return daily_summary

def generate_monthly_sales_summary():
    """Generate monthly sales and revenue statistics."""

    sales = load_sales()

    if sales.empty:
        return pd.DataFrame(
            columns=["month", "total_units_sold", "total_revenue"]
        )

    sales = sales.copy()
    sales["date"] = pd.to_datetime(sales["date"])

    sales["revenue"] = (
        sales["units_sold"] * sales["selling_price"]
    )

    sales["month"] = sales["date"].dt.to_period("M")

    monthly_summary = sales.groupby("month").agg(
        total_units_sold=("units_sold", "sum"),
        total_revenue=("revenue", "sum")
    ).reset_index()

    monthly_summary["month"] = monthly_summary["month"].astype(str)

    return monthly_summary


def analyse_sales_by_product(product_id):
    """Return sales information for a particular product."""
    sales = load_sales()

    return sales[sales["product_id"] == product_id]

def get_product_sales_summary(product_id):
    """Return sales statistics for a particular product."""

    sales = analyse_sales_by_product(product_id)

    if sales.empty:
        return {
            "product_id": product_id,
            "total_units_sold": 0,
            "total_revenue": 0,
            "average_selling_price": 0,
            "total_records": 0
        }

    total_units = sales["units_sold"].sum()

    total_revenue = (
        sales["units_sold"] * sales["selling_price"]
    ).sum()

    average_price = total_revenue / total_units

    return {
        "product_id": product_id,
        "total_units_sold": total_units,
        "total_revenue": total_revenue,
        "average_selling_price": average_price,
        "total_records": len(sales)
    }


def analyse_sales_by_store(store_id):
    """Return sales information for a particular store."""
    if store_id not in VALID_STORES:
        raise ValueError("Invalid store ID.")

    sales = load_sales()

    return sales[sales["store_id"] == store_id]

def get_store_sales_summary(store_id):
    """Return sales statistics for a particular store."""

    sales = analyse_sales_by_store(store_id)

    if sales.empty:
        return {
            "store_id": store_id,
            "total_units_sold": 0,
            "total_revenue": 0,
            "average_selling_price": 0,
            "total_records": 0
        }

    total_units = sales["units_sold"].sum()

    total_revenue = (
        sales["units_sold"] * sales["selling_price"]
    ).sum()

    average_price = total_revenue / total_units

    return {
        "store_id": store_id,
        "total_units_sold": total_units,
        "total_revenue": total_revenue,
        "average_selling_price": average_price,
        "total_records": len(sales)
    }



def calculate_total_revenue():
    """Calculate total revenue from all sales."""
    sales = load_sales()

    return (
        sales["units_sold"] * sales["selling_price"]
    ).sum()


def generate_sales_summary():
    """Generate overall sales statistics."""

    sales = load_sales()

    if sales.empty:
        return {
            "total_sales_records": len(sales),
            "total_units_sold": 0,
            "total_revenue": 0,
            "unique_products": 0,
            "stores_involved": 0,
            "average_selling_price": 0,
            "highest_revenue_product": None,
            "highest_revenue_store": None
        }

    sales = sales.copy()
    sales["revenue"] = sales["units_sold"] * sales["selling_price"]

    total_units = sales["units_sold"].sum()
    total_revenue = sales["revenue"].sum()

    product_revenue = sales.groupby("product_id")["revenue"].sum()
    store_revenue = sales.groupby("store_id")["revenue"].sum()

    return {
        "total_transactions": len(sales),
        "total_units_sold": total_units,
        "total_revenue": total_revenue,
        "unique_products": sales["product_id"].nunique(),
        "stores_involved": sales["store_id"].nunique(),
        "average_selling_price": total_revenue / total_units,
        "highest_revenue_product": product_revenue.idxmax(),
        "highest_revenue_store": store_revenue.idxmax()
    }