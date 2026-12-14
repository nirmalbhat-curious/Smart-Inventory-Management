import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

PRODUCTS_FILE = BASE_DIR / "shared_data" / "products.csv"
INVENTORY_FILE = BASE_DIR / "shared_data" / "inventory.csv"


# Load product data
def load_products():
    return pd.read_csv(PRODUCTS_FILE)


# Load inventory data
def load_inventory():
    return pd.read_csv(INVENTORY_FILE)


# Add a new product
def add_product(product_id, product_name, category, unit_price, reorder_level):

    products = load_products()

    if product_id in products["product_id"].values:
        raise ValueError("Product already exists.")

    if not product_name or not category:
        raise ValueError("Product name and category cannot be empty.")

    if unit_price < 0 or reorder_level < 0:
        raise ValueError("Price and reorder level cannot be negative.")

    new_product = pd.DataFrame([{
        "product_id": product_id,
        "product_name": product_name,
        "category": category,
        "unit_price": unit_price,
        "reorder_level": reorder_level
    }])

    products = pd.concat([products, new_product], ignore_index=True)
    products.to_csv(PRODUCTS_FILE, index=False)


# View all products
def view_products():
    return load_products()


# View a particular product
def view_product(product_id):

    products = load_products()
    product = products[products["product_id"] == product_id]

    if product.empty:
        raise ValueError("Product not found.")

    return product


# Update product information
def update_product(product_id, **updates):

    products = load_products()

    if product_id not in products["product_id"].values:
        raise ValueError("Product not found.")

    allowed_fields = [
        "product_name", "category", "unit_price", "reorder_level"
    ]

    for field, value in updates.items():

        if field not in allowed_fields:
            raise ValueError(f"Invalid field: {field}")

        if field in ["unit_price", "reorder_level"] and value < 0:
            raise ValueError(f"{field} cannot be negative.")

        if field in ["product_name", "category"] and not value:
            raise ValueError(f"{field} cannot be empty.")

        products.loc[products["product_id"] == product_id, field] = value

    products.to_csv(PRODUCTS_FILE, index=False)


# View stock quantities
def view_stock(store_id=None):

    inventory = load_inventory()

    if store_id:
        inventory = inventory[inventory["store_id"] == store_id]

    return inventory


# Update stock quantity
def update_stock(store_id, product_id, quantity_change):

    inventory = load_inventory()

    if product_id not in load_products()["product_id"].values:
        raise ValueError("Product not found.")

    if store_id not in ["S001", "S002", "S003"]:
        raise ValueError("Invalid store ID.")

    record = (
        (inventory["store_id"] == store_id) &
        (inventory["product_id"] == product_id)
    )

    if not record.any():
        if quantity_change < 0:
            raise ValueError("Insufficient stock.")

        new_record = pd.DataFrame([{
            "store_id": store_id,
            "product_id": product_id,
            "quantity": quantity_change
        }])

        inventory = pd.concat([inventory, new_record], ignore_index=True)

    else:
        current_quantity = inventory.loc[record, "quantity"].iloc[0]
        new_quantity = current_quantity + quantity_change

        if new_quantity < 0:
            raise ValueError("Stock cannot become negative.")

        inventory.loc[record, "quantity"] = new_quantity

    inventory.to_csv(INVENTORY_FILE, index=False)


# Identify products below reorder level
def get_low_stock_products():

    products = load_products()
    inventory = load_inventory()

    result = inventory.merge(products, on="product_id")

    low_stock = result[result["quantity"] < result["reorder_level"]]

    return low_stock