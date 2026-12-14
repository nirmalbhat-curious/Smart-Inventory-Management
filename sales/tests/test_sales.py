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

        sales_manager.SALES_FILE = Path(self.temp_dir.name) / "sales.csv"

        pd.DataFrame(columns=[
            "date",
            "store_id",
            "product_id",
            "units_sold",
            "selling_price"
        ]).to_csv(sales_manager.SALES_FILE, index=False)

    def tearDown(self):
        sales_manager.SALES_FILE = self.original_file
        self.temp_dir.cleanup()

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


if __name__ == "__main__":
    unittest.main()