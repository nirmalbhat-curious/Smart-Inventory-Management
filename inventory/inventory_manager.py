import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

PRODUCTS_FILE = BASE_DIR / "shared_data" / "products.csv"
INVENTORY_FILE = BASE_DIR / "shared_data" / "inventory.csv"

STORES = ["S001", "S002", "S003"]

PRODUCT_COLUMNS = [
    "product_id",
    "product_name",
    "category",
    "unit_price",
    "reorder_level"
]

INVENTORY_COLUMNS = [
    "store_id",
    "product_id",
    "quantity"
]


# Validate CSV columns
def validate_columns(data, required_columns):
    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )


# Load product data
def load_products():
    products = pd.read_csv(PRODUCTS_FILE)
    validate_columns(products, PRODUCT_COLUMNS)
    return products


# Load inventory data
def load_inventory():
    inventory = pd.read_csv(INVENTORY_FILE)
    validate_columns(inventory, INVENTORY_COLUMNS)
    return inventory

# Add a new product
def add_product(product_id, product_name, category, unit_price, reorder_level):

    products = load_products()

    # Check empty fields
    if not isinstance(product_id, str) or not product_id.strip():
        raise ValueError("Product ID cannot be empty.")

    if not isinstance(product_name, str) or not product_name.strip():
        raise ValueError("Product name cannot be empty.")

    if not isinstance(category, str) or not category.strip():
        raise ValueError("Category cannot be empty.")

    # Check duplicate product
    if product_id in products["product_id"].values:
        raise ValueError("Product already exists.")

    # Validate numerical values
    try:
        unit_price = float(unit_price)
        reorder_level = float(reorder_level)
    except (ValueError, TypeError):
        raise ValueError("Price and reorder level must be numeric.")

    if not (
        float("-inf") < unit_price < float("inf")
        and float("-inf") < reorder_level < float("inf")
    ):
        raise ValueError("Price and reorder level must be finite numbers.")

    if unit_price < 0 or reorder_level < 0:
        raise ValueError("Price and reorder level cannot be negative.")

    # Create new product
    new_product = pd.DataFrame([{
        "product_id": product_id.strip(),
        "product_name": product_name.strip(),
        "category": category.strip(),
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

    if not updates:
        raise ValueError("No updates provided.")

    allowed_fields = [
        "product_name",
        "category",
        "unit_price",
        "reorder_level"
    ]

    # Validate all updates before modifying the DataFrame
    for field, value in updates.items():

        if field not in allowed_fields:
            raise ValueError(f"Invalid field: {field}")

        if field in ["product_name", "category"]:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} cannot be empty.")

        if field in ["unit_price", "reorder_level"]:
            try:
                value = float(value)
            except (ValueError, TypeError):
                raise ValueError(f"{field} must be numeric.")

            if not pd.notna(value) or not float("-inf") < value < float("inf"):
                raise ValueError(f"{field} must be a valid number.")

            if value < 0:
                raise ValueError(f"{field} cannot be negative.")

            updates[field] = value

    for field, value in updates.items():

        if field in ["product_name", "category"]:
            value = value.strip()

        products.loc[products["product_id"] == product_id, field] = value

    products.to_csv(PRODUCTS_FILE, index=False)

# View stock quantities
def view_stock(store_id=None):

    inventory = load_inventory()

    if store_id is not None:

        if store_id not in STORES:
            raise ValueError("Invalid store ID.")

        inventory = inventory[
            inventory["store_id"] == store_id
        ]

    return inventory


# Update stock quantity
def update_stock(store_id, product_id, quantity_change):

    # Validate store
    if store_id not in STORES:
        raise ValueError("Invalid store ID.")

    # Validate product
    products = load_products()

    if product_id not in products["product_id"].values:
        raise ValueError("Product not found.")

    # Validate quantity change
    if isinstance(quantity_change, bool):
        raise ValueError("Quantity change must be an integer.")

    try:
        numeric_change = float(quantity_change)
    except (ValueError, TypeError):
        raise ValueError("Quantity change must be numeric.")

    if not pd.notna(numeric_change) or not numeric_change.is_integer():
        raise ValueError("Quantity change must be a valid integer.")

    quantity_change = int(numeric_change)

    # Load inventory
    inventory = load_inventory()

    record = (
        (inventory["store_id"] == store_id) &
        (inventory["product_id"] == product_id)
    )

    # Prevent duplicate inventory records
    if inventory[record].shape[0] > 1:
        raise ValueError("Duplicate inventory records found.")

    if not record.any():

        if quantity_change < 0:
            raise ValueError("Insufficient stock.")

        new_record = pd.DataFrame([{
            "store_id": store_id,
            "product_id": product_id,
            "quantity": quantity_change
        }])

        inventory = pd.concat(
            [inventory, new_record],
            ignore_index=True
        )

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

    # Create combinations of every store and product
    all_combinations = pd.MultiIndex.from_product(
        [STORES, products["product_id"]],
        names=["store_id", "product_id"]
    ).to_frame(index=False)

    # Add existing inventory quantities
    result = all_combinations.merge(
        inventory,
        on=["store_id", "product_id"],
        how="left"
    )

    # Treat missing stock records as zero
    result["quantity"] = result["quantity"].fillna(0)

    # Add product information
    result = result.merge(products, on="product_id")

    # Find products below reorder level
    low_stock = result[
        result["quantity"] < result["reorder_level"]
    ]

    return low_stock
