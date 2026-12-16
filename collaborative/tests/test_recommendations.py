import unittest
import tempfile
from pathlib import Path
import pandas as pd

from collaborative import recommendation_engine as engine


class TestRecommendationEngine(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_files = {
            "PRODUCTS_FILE": engine.PRODUCTS_FILE,
            "INVENTORY_FILE": engine.INVENTORY_FILE,
            "SALES_FILE": engine.SALES_FILE,
            "PREDICTIONS_FILE": engine.PREDICTIONS_FILE,
            "RECOMMENDATIONS_FILE": engine.RECOMMENDATIONS_FILE
        }

        temp_path = Path(self.temp_dir.name)

        engine.PRODUCTS_FILE = temp_path / "products.csv"
        engine.INVENTORY_FILE = temp_path / "inventory.csv"
        engine.SALES_FILE = temp_path / "sales.csv"
        engine.PREDICTIONS_FILE = temp_path / "predictions.csv"
        engine.RECOMMENDATIONS_FILE = temp_path / "recommendations.csv"

        pd.DataFrame([
            ["P001", "Rice", "Grocery", 50, 10]
        ], columns=[
            "product_id", "product_name", "category",
            "unit_price", "reorder_level"
        ]).to_csv(engine.PRODUCTS_FILE, index=False)

        pd.DataFrame([
            ["S001", "P001", 100],
            ["S002", "P001", 20],
            ["S003", "P001", 30]
        ], columns=[
            "store_id", "product_id", "quantity"
        ]).to_csv(engine.INVENTORY_FILE, index=False)

        pd.DataFrame(columns=[
            "date", "store_id", "product_id",
            "units_sold", "selling_price"
        ]).to_csv(engine.SALES_FILE, index=False)

        pd.DataFrame([
            ["2026-12-14", "S001", "P001", 40],
            ["2026-12-14", "S002", "P001", 50],
            ["2026-12-14", "S003", "P001", 20]
        ], columns=[
            "forecast_date", "store_id",
            "product_id", "predicted_units"
        ]).to_csv(engine.PREDICTIONS_FILE, index=False)

    def tearDown(self):

        for name, value in self.original_files.items():
            setattr(engine, name, value)

        self.temp_dir.cleanup()

    def test_generate_recommendations(self):

        result = engine.generate_recommendations()

        self.assertEqual(len(result), 3)

    def test_stock_transfer(self):

        result = engine.generate_recommendations()

        s002 = result[result["store_id"] == "S002"].iloc[0]

        self.assertIn("Transfer", s002["reason"])

    def test_restocking_recommendation(self):

        result = engine.generate_recommendations()

        s002 = result[result["store_id"] == "S002"].iloc[0]

        self.assertEqual(
            s002["recommended_order_quantity"], 0
        )

    def test_excess_stock_detection(self):

        result = engine.generate_recommendations()

        s001 = result[result["store_id"] == "S001"].iloc[0]

        self.assertIn("surplus", s001["reason"])

    def test_export_recommendations(self):

        engine.export_recommendations()

        self.assertTrue(engine.RECOMMENDATIONS_FILE.exists())

        exported = pd.read_csv(engine.RECOMMENDATIONS_FILE)

        self.assertEqual(len(exported), 3)

    def test_restocking_when_transfer_is_insufficient(self):

        predictions = pd.read_csv(engine.PREDICTIONS_FILE)

        predictions.loc[
            predictions["store_id"] == "S002",
            "predicted_units"
        ] = 200

        predictions.to_csv(engine.PREDICTIONS_FILE, index=False)

        result = engine.generate_recommendations()

        s002 = result[result["store_id"] == "S002"].iloc[0]

        self.assertGreater(
            s002["recommended_order_quantity"], 0
        )

    def test_missing_inventory_entry(self):
        inventory = pd.read_csv(engine.INVENTORY_FILE)

        inventory = inventory[
            inventory["store_id"] != "S003"
        ]

        inventory.to_csv(engine.INVENTORY_FILE, index=False)

        result = engine.generate_recommendations()

        s003 = result[result["store_id"] == "S003"].iloc[0]

        self.assertEqual(s003["current_stock"], 0)
        self.assertEqual(len(result), 3)

    def test_all_stores_receive_recommendations(self):
        result = engine.generate_recommendations()

        self.assertEqual(
            set(result["store_id"]),
            {"S001", "S002", "S003"}
        )

    def test_unknown_product_validation(self):
        inventory = pd.read_csv(engine.INVENTORY_FILE)

        inventory.loc[0, "product_id"] = "P999"

        inventory.to_csv(engine.INVENTORY_FILE, index=False)

        with self.assertRaises(ValueError):
            engine.generate_recommendations()

    def test_invalid_prediction_validation(self):
        predictions = pd.read_csv(engine.PREDICTIONS_FILE)

        predictions["predicted_units"] = (
            predictions["predicted_units"].astype(str)
        )
        
        predictions.loc[0, "predicted_units"] = "invalid"

        predictions.to_csv(engine.PREDICTIONS_FILE, index=False)

        with self.assertRaises(ValueError):
            engine.generate_recommendations()

    def test_missing_prediction_validation(self):
        predictions = pd.read_csv(engine.PREDICTIONS_FILE)

        predictions = predictions[
            predictions["store_id"] != "S003"
        ]

        predictions.to_csv(
            engine.PREDICTIONS_FILE,
            index=False
        )

        with self.assertRaises(ValueError):
            engine.generate_recommendations()

    def test_transfer_explained_for_both_stores(self):
        result = engine.generate_recommendations()

        donor = result[
            result["store_id"] == "S001"
        ].iloc[0]

        receiver = result[
            result["store_id"] == "S002"
        ].iloc[0]

        self.assertIn("Transfer", donor["reason"])
        self.assertIn("S002", donor["reason"])

        self.assertIn("Transfer", receiver["reason"])
        self.assertIn("S001", receiver["reason"])

    def test_unknown_sales_product_validation(self):
        sales = pd.read_csv(engine.SALES_FILE)

        sales.loc[0] = [
            "2026-12-14", "S001", "P999", 10, 50
        ]

        sales.to_csv(engine.SALES_FILE, index=False)

        with self.assertRaises(ValueError):
            engine.generate_recommendations()

if __name__ == "__main__":
    unittest.main()