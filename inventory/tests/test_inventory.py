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

if __name__ == "__main__":
    unittest.main()