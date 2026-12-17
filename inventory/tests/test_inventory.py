import unittest
import pandas as pd
import tempfile
from pathlib import Path

from inventory import inventory_manager as im


class TestInventoryManager(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.products_file = Path(self.temp_dir.name) / "products.csv"
        self.inventory_file = Path(self.temp_dir.name) / "inventory.csv"

        # Redirect module operations to temporary test files
        im.PRODUCTS_FILE = self.products_file
        im.INVENTORY_FILE = self.inventory_file

        # Sample products
        products = pd.DataFrame([
            ["P001", "Laptop", "Electronics", 50000, 10],
            ["P002", "Mouse", "Accessories", 500, 20]
        ], columns=[
            "product_id", "product_name", "category",
            "unit_price", "reorder_level"
        ])

        # Sample inventory
        inventory = pd.DataFrame([
            ["S001", "P001", 15],
            ["S001", "P002", 5],
            ["S002", "P001", 8]
        ], columns=["store_id", "product_id", "quantity"])

        products.to_csv(self.products_file, index=False)
        inventory.to_csv(self.inventory_file, index=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_add_product(self):
        im.add_product("P003", "Keyboard", "Accessories", 1000, 15)

        products = im.load_products()
        self.assertEqual(len(products), 3)

    def test_duplicate_product(self):
        with self.assertRaises(ValueError):
            im.add_product("P001", "Laptop", "Electronics", 50000, 10)

    def test_update_stock(self):
        im.update_stock("S001", "P001", 5)

        inventory = im.load_inventory()
        quantity = inventory.loc[
            (inventory["store_id"] == "S001") &
            (inventory["product_id"] == "P001"),
            "quantity"
        ].iloc[0]

        self.assertEqual(quantity, 20)

    def test_prevent_negative_stock(self):
        with self.assertRaises(ValueError):
            im.update_stock("S001", "P001", -20)

    def test_low_stock(self):
        low_stock = im.get_low_stock_products()

        self.assertTrue(
            ((low_stock["store_id"] == "S001") &
             (low_stock["product_id"] == "P002")).any()
        )

    def test_view_product(self):
        product = im.view_product("P001")
        self.assertEqual(product.iloc[0]["product_name"], "Laptop")

    def test_update_product(self):
        im.update_product("P001", unit_price=55000)

        products = im.load_products()
        price = products.loc[
            products["product_id"] == "P001", "unit_price"
        ].iloc[0]

        self.assertEqual(price, 55000)

    def test_add_stock_record(self):
        im.update_stock("S003", "P001", 10)

        inventory = im.load_inventory()
        record = inventory[
            (inventory["store_id"] == "S003") &
            (inventory["product_id"] == "P001")
        ]

        self.assertEqual(record.iloc[0]["quantity"], 10)

    def test_invalid_store(self):
        with self.assertRaises(ValueError):
            im.update_stock("S004", "P001", 10)

    def test_empty_product_id(self):
        with self.assertRaises(ValueError):
            im.add_product("", "Keyboard", "Accessories", 1000, 15)

    def test_empty_product_name(self):
        with self.assertRaises(ValueError):
            im.add_product("P003", "", "Accessories", 1000, 15)

    def test_empty_category(self):
        with self.assertRaises(ValueError):
            im.add_product("P003", "Keyboard", "", 1000, 15)

    def test_negative_product_price(self):
        with self.assertRaises(ValueError):
            im.add_product("P003", "Keyboard", "Accessories", -100, 15)

    def test_non_numeric_product_price(self):
        with self.assertRaises(ValueError):
            im.add_product("P003", "Keyboard", "Accessories", "abc", 15)

    def test_update_product_name(self):
        im.update_product("P001", product_name="Gaming Laptop")

        products = im.load_products()
        name = products.loc[
            products["product_id"] == "P001", "product_name"
        ].iloc[0]

        self.assertEqual(name, "Gaming Laptop")

    def test_update_product_negative_reorder_level(self):
        with self.assertRaises(ValueError):
            im.update_product("P001", reorder_level=-5)

    def test_update_product_invalid_field(self):
        with self.assertRaises(ValueError):
            im.update_product("P001", unknown_field=100)

    def test_update_product_empty_updates(self):
        with self.assertRaises(ValueError):
            im.update_product("P001")

    def test_update_product_invalid_name(self):
        with self.assertRaises(ValueError):
            im.update_product("P001", product_name="   ")

    def test_view_stock_by_store(self):
        stock = im.view_stock("S001")

        self.assertTrue(
            (stock["store_id"] == "S001").all()
        )

    def test_view_stock_invalid_store(self):
        with self.assertRaises(ValueError):
            im.view_stock("S004")

    def test_update_stock_non_numeric(self):
        with self.assertRaises(ValueError):
            im.update_stock("S001", "P001", "abc")

    def test_update_stock_decimal(self):
        with self.assertRaises(ValueError):
            im.update_stock("S001", "P001", 2.5)

    def test_update_stock_invalid_product(self):
        with self.assertRaises(ValueError):
            im.update_stock("S001", "P999", 5)

    def test_update_stock_boolean(self):
        with self.assertRaises(ValueError):
            im.update_stock("S001", "P001", True)

    def test_update_stock_duplicate_records(self):
        inventory = im.load_inventory()

        duplicate = pd.DataFrame([
            ["S001", "P001", 10]
        ], columns=["store_id", "product_id", "quantity"])

        inventory = pd.concat([inventory, duplicate], ignore_index=True)
        inventory.to_csv(im.INVENTORY_FILE, index=False)

        with self.assertRaises(ValueError):
            im.update_stock("S001", "P001", 5)

    def test_missing_inventory_treated_as_zero(self):
        low_stock = im.get_low_stock_products()

        record = low_stock[
            (low_stock["store_id"] == "S003") &
            (low_stock["product_id"] == "P002")
        ]

        self.assertFalse(record.empty)
        self.assertEqual(record.iloc[0]["quantity"], 0)

    def test_low_stock_returns_product_details(self):
        low_stock = im.get_low_stock_products()

        self.assertIn("product_name", low_stock.columns)
        self.assertIn("reorder_level", low_stock.columns)
        self.assertIn("quantity", low_stock.columns)

    def test_add_product_infinite_price(self):
        with self.assertRaises(ValueError):
            im.add_product(
                "P003", "Keyboard", "Accessories", float("inf"), 15
            )

    def test_add_product_infinite_reorder_level(self):
        with self.assertRaises(ValueError):
            im.add_product(
                "P003", "Keyboard", "Accessories", 1000, float("inf")
            )

if __name__ == "__main__":
    unittest.main()
