import pandas as pd
import random
from datetime import datetime, timedelta

random.seed(42)

records = []

stores = ["S001", "S002", "S003"]
products = ["P001", "P002", "P003", "P004", "P005"]

start_date = datetime(2026, 10, 1)

for store in stores:
    for product in products:

        base_sales = random.randint(15, 50)

        for day in range(60):

            date = start_date + timedelta(days=day)

            # Generate slightly varying sales
            units_sold = max(
                0,
                int(base_sales + random.randint(-8, 8))
            )

            selling_price = random.randint(50, 500)

            records.append({
                "date": date.strftime("%Y-%m-%d"),
                "store_id": store,
                "product_id": product,
                "units_sold": units_sold,
                "selling_price": selling_price
            })

df = pd.DataFrame(records)

df.to_csv(
    "prediction/tests/test_sales.csv",
    index=False
)

print("Synthetic sales dataset created!")
print("Total records:", len(df))
print(df.head())