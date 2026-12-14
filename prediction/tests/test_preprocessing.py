import pandas as pd
from prediction.data_preprocessing import preprocess_data

data = {
    "date": ["2026-12-01", "2026-12-02", "invalid"],
    "store_id": ["S001", "S001", "S001"],
    "product_id": ["P001", "P001", "P001"],
    "units_sold": [20, -5, 30],
    "selling_price": [100, 100, 100]
}

df = pd.DataFrame(data)

cleaned_df = preprocess_data(df)

print("Original rows:", len(df))
print("Cleaned rows:", len(cleaned_df))
print(cleaned_df)

duplicate_data = pd.DataFrame({
    "date": ["2026-12-01", "2026-12-01"],
    "store_id": ["S001", "S001"],
    "product_id": ["P001", "P001"],
    "units_sold": [20, 25],
    "selling_price": [100, 100]
})

result = preprocess_data(duplicate_data)

print("\nDuplicate test:")
print("Rows before:", len(duplicate_data))
print("Rows after:", len(result))
print(result)

missing_data = pd.DataFrame({
    "date": ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"],
    "store_id": ["S001", "S001", "S001", "S001"],
    "product_id": ["P001", "P002", None, "P004"],
    "units_sold": [20, None, 30, 40],
    "selling_price": [100, 100, 100, None]
})

result = preprocess_data(missing_data)

print("\nMissing-value test:")
print("Rows before:", len(missing_data))
print("Rows after:", len(result))
print(result)