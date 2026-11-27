
import pandas as pd
from pathlib import Path

dataset_path = Path("data/elderlysafe_final.parquet")

print("Loading GrandGuard dataset...")

if not dataset_path.exists():
    print(f"Dataset not found at: {dataset_path.resolve()}")
else:
    df = pd.read_parquet(dataset_path)

    print("\n--- DATASET INFORMATION ---")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\n--- COLUMN NAMES ---")
    print(df.columns.tolist())

    print("\n--- FIRST 5 ROWS ---")
    print(df.head().to_string())

    print("\n--- MISSING VALUES ---")
    print(df.isnull().sum())

    print("\nDataset loaded successfully!")
    
    
    
print("\n--- DATASET SHAPE ---")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n--- RISK TYPE DISTRIBUTION ---")
print(df["risk_type"].value_counts().to_string())

print("\n--- RESPONSE AVAILABILITY ---")
print("Both responses missing:",
      (df["safe_response"].isna() &
       df["unsafe_response"].isna()).sum())

print("Safe response available:",
      df["safe_response"].notna().sum())

print("Unsafe response available:",
      df["unsafe_response"].notna().sum())

print("\n--- SAMPLE ROWS ---")
print(df.head(3).to_string())

