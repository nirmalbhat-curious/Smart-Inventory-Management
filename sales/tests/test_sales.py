import unittest
import tempfile
from pathlib import Path
import pandas as pd

from sales import sales_manager


class TestSalesManager(unittest.TestCase):

    def setUp(self):
        # Create a temporary CSV for testing.
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_file = sales_manager.SALES_FILE

        self.original_inventory_file = (
            sales_manager.inventory_manager.INVENTORY_FILE
        )

        self.original_products_file = (
            sales_manager.inventory_manager.PRODUCTS_FILE
        )

        sales_manager.SALES_FILE = Path(self.temp_dir.name) / "sales.csv"

        pd.DataFrame(columns=[
            "date",
            "store_id",
            "product_id",
            "units_sold",
            "selling_price"
        ]).to_csv(sales_manager.SALES_FILE, index=False)

        sales_manager.inventory_manager.PRODUCTS_FILE = (
            Path(self.temp_dir.name) / "products.csv"
        )

        products_data = pd.DataFrame([
            {
                "product_id": f"P{i:03d}",
                "product_name": f"Product {i}",
                "category": "Test",
                "unit_price": 100,
                "reorder_level": 10
            }
            for i in range(1, 6)
        ])

        products_data.to_csv(
            sales_manager.inventory_manager.PRODUCTS_FILE,
            index=False
        )

        sales_manager.inventory_manager.INVENTORY_FILE = (
            Path(self.temp_dir.name) / "inventory.csv"
        )

        # Give every store-product combination sufficient test stock.
        inventory_data = pd.DataFrame([
            {
                "store_id": store,
                "product_id": product,
                "quantity": 1000
            }
            for store in ["S001", "S002", "S003"]
            for product in ["P001", "P002", "P003", "P004", "P005"]
        ])

        inventory_data.to_csv(
            sales_manager.inventory_manager.INVENTORY_FILE,
            index=False
        )


    def tearDown(self):
        sales_manager.SALES_FILE = self.original_file
        self.temp_dir.cleanup()

        sales_manager.inventory_manager.INVENTORY_FILE = (
            self.original_inventory_file
        )

        sales_manager.inventory_manager.PRODUCTS_FILE = (
            self.original_products_file
        )

    def test_record_sale(self):
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 5, 100
        )

        sales = sales_manager.view_sales_history()

        self.assertEqual(len(sales), 1)
        self.assertEqual(sales.iloc[0]["units_sold"], 5)

    def test_combine_same_day_sales(self):
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 5, 100
        )
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 3, 200
        )

        sales = sales_manager.view_sales_history()

        self.assertEqual(len(sales), 1)
        self.assertEqual(sales.iloc[0]["units_sold"], 8)
        self.assertAlmostEqual(sales.iloc[0]["selling_price"], 137.5)

    def test_invalid_store(self):
        with self.assertRaises(ValueError):
            sales_manager.record_sale(
                "2026-12-14", "S004", "P001", 5, 100
            )

    def test_invalid_quantity(self):
        with self.assertRaises(ValueError):
            sales_manager.record_sale(
                "2026-12-14", "S001", "P001", -5, 100
            )

    def test_sales_by_product(self):
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 5, 100
        )

        result = sales_manager.analyse_sales_by_product("P001")

        self.assertEqual(len(result), 1)

    def test_sales_by_store(self):
        sales_manager.record_sale(
            "2026-12-14", "S002", "P001", 5, 100
        )

        result = sales_manager.analyse_sales_by_store("S002")

        self.assertEqual(len(result), 1)

    def test_total_revenue(self):
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 5, 100
        )

        self.assertEqual(sales_manager.calculate_total_revenue(), 500)

    def test_sales_summary(self):
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 5, 100
        )

        summary = sales_manager.generate_sales_summary()

        self.assertEqual(summary["total_units_sold"], 5)
        self.assertEqual(summary["total_revenue"], 500)

    def test_missing_sales_file(self):
        sales_manager.SALES_FILE.unlink()

        with self.assertRaises(FileNotFoundError):
                sales_manager.load_sales()

    def test_missing_columns(self):
        pd.DataFrame({
            "date": ["2026-12-14"],
            "store_id": ["S001"]
        }).to_csv(sales_manager.SALES_FILE, index=False)

        with self.assertRaises(ValueError):
            sales_manager.load_sales()

    def test_empty_sales_history(self):
        sales = sales_manager.load_sales()

        self.assertTrue(sales.empty)
        self.assertEqual(list(sales.columns), sales_manager.COLUMNS)

    def test_invalid_selling_price(self):
        invalid_prices = [0, -100, float("nan"), float("inf")]

        for price in invalid_prices:
            with self.subTest(price=price):
                with self.assertRaises(ValueError):
                    sales_manager.record_sale(
                        "2026-12-14", "S001", "P001", 5, price
                    )

    def test_invalid_date(self):
        with self.assertRaises(ValueError):
            sales_manager.record_sale(
                "not-a-date", "S001", "P001", 5, 100
            )

    def test_empty_product_id(self):
        with self.assertRaises(ValueError):
            sales_manager.record_sale(
                "2026-12-14", "S001", "   ", 5, 100
            )

    def test_non_integer_quantity(self):
        with self.assertRaises(ValueError):
            sales_manager.record_sale(
                "2026-12-14", "S001", "P001", 2.5, 100
            )

    def test_revenue_preserved_after_combining_sales(self):
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 5, 100
        )
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 3, 200
        )

        self.assertAlmostEqual(
            sales_manager.calculate_total_revenue(), 1100
        )

    def test_product_sales_summary(self):
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 5, 100
        )

        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 3, 200
        )

        summary = sales_manager.get_product_sales_summary("P001")

        self.assertEqual(summary["total_units_sold"], 8)
        self.assertAlmostEqual(summary["total_revenue"], 1100)
        self.assertAlmostEqual(summary["average_selling_price"], 137.5)
        self.assertEqual(summary["total_records"], 1)

    def test_store_sales_summary(self):
        sales_manager.record_sale(
            "2026-12-14", "S002", "P001", 5, 100
        )

        sales_manager.record_sale(
            "2026-12-14", "S002", "P002", 3, 200
        )

        summary = sales_manager.get_store_sales_summary("S002")

        self.assertEqual(summary["total_units_sold"], 8)
        self.assertEqual(summary["total_revenue"], 1100)
        self.assertAlmostEqual(summary["average_selling_price"], 137.5)
        self.assertEqual(summary["total_records"], 2)

    def test_extended_sales_summary(self):
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 5, 100
        )

        sales_manager.record_sale(
            "2026-12-14", "S002", "P002", 3, 200
        )

        summary = sales_manager.generate_sales_summary()

        self.assertAlmostEqual(summary["average_selling_price"], 137.5)
        self.assertEqual(summary["highest_revenue_product"], "P002")
        self.assertEqual(summary["highest_revenue_store"], "S002")

    def test_empty_extended_sales_summary(self):
        summary = sales_manager.generate_sales_summary()

        self.assertEqual(summary["total_revenue"], 0)
        self.assertEqual(summary["average_selling_price"], 0)
        self.assertIsNone(summary["highest_revenue_product"])
        self.assertIsNone(summary["highest_revenue_store"])

    def test_sales_by_date(self):
        sales_manager.record_sale(
            "2026-12-01", "S001", "P001", 5, 100
        )

        sales_manager.record_sale(
            "2026-12-10", "S001", "P002", 3, 200
        )

        sales_manager.record_sale(
            "2026-12-20", "S001", "P003", 2, 150
        )

        result = sales_manager.analyse_sales_by_date(
            "2026-12-01", "2026-12-15"
        )

        self.assertEqual(len(result), 2)

    def test_daily_sales_summary(self):
        sales_manager.record_sale(
            "2026-12-01", "S001", "P001", 5, 100
        )

        sales_manager.record_sale(
            "2026-12-01", "S002", "P002", 3, 200
        )

        sales_manager.record_sale(
            "2026-12-02", "S001", "P001", 2, 150
        )

        summary = sales_manager.generate_daily_sales_summary()

        self.assertEqual(len(summary), 2)
        self.assertEqual(summary.iloc[0]["total_units_sold"], 8)
        self.assertEqual(summary.iloc[0]["total_revenue"], 1100)


    def test_monthly_sales_summary(self):
        sales_manager.record_sale(
            "2026-12-01", "S001", "P001", 5, 100
        )

        sales_manager.record_sale(
            "2026-12-15", "S002", "P002", 3, 200
        )

        sales_manager.record_sale(
            "2026-11-10", "S001", "P001", 2, 150
        )

        summary = sales_manager.generate_monthly_sales_summary()

        self.assertEqual(len(summary), 2)
        self.assertEqual(summary.iloc[0]["month"], "2026-11")
        self.assertEqual(summary.iloc[0]["total_revenue"], 300)
        self.assertEqual(summary.iloc[1]["total_revenue"], 1100)


    def test_empty_monthly_sales_summary(self):
        summary = sales_manager.generate_monthly_sales_summary()

        self.assertTrue(summary.empty)
        self.assertEqual(
            list(summary.columns),
            ["month", "total_units_sold", "total_revenue"]
        )


    def test_invalid_date_range(self):
        with self.assertRaises(ValueError):
            sales_manager.analyse_sales_by_date(
                "2026-12-20", "2026-12-01"
            )


    def test_empty_product_sales_summary(self):
        summary = sales_manager.get_product_sales_summary("P999")

        self.assertEqual(summary["total_units_sold"], 0)
        self.assertEqual(summary["total_revenue"], 0)
        self.assertEqual(summary["total_records"], 0)

    def test_empty_store_sales_summary(self):
        summary = sales_manager.get_store_sales_summary("S003")

        self.assertEqual(summary["total_units_sold"], 0)
        self.assertEqual(summary["total_revenue"], 0)
        self.assertEqual(summary["total_records"], 0)

    def test_invalid_store_sales_summary(self):
        with self.assertRaises(ValueError):
            sales_manager.get_store_sales_summary("S999")

    def test_record_sale_deducts_inventory(self):
        sales_manager.record_sale(
            "2026-12-14", "S001", "P001", 5, 100
        )

        inventory = sales_manager.inventory_manager.load_inventory()

        stock = inventory.loc[
            (inventory["store_id"] == "S001") &
            (inventory["product_id"] == "P001"),
            "quantity"
        ].iloc[0]

        self.assertEqual(stock, 995)

    def test_insufficient_stock_rejects_sale(self):
        inventory_file = (
            sales_manager.inventory_manager.INVENTORY_FILE
        )

        inventory = pd.read_csv(inventory_file)

        mask = (
            (inventory["store_id"] == "S001") &
            (inventory["product_id"] == "P001")
        )

        inventory.loc[mask, "quantity"] = 2
        inventory.to_csv(inventory_file, index=False)

        with self.assertRaises(ValueError):
            sales_manager.record_sale(
                "2026-12-14", "S001", "P001", 5, 100
            )

        self.assertTrue(
            sales_manager.view_sales_history().empty
        )

        inventory = pd.read_csv(inventory_file)

        remaining_stock = inventory.loc[mask, "quantity"].iloc[0]

        self.assertEqual(remaining_stock, 2)



if __name__ == "__main__":
    unittest.main()