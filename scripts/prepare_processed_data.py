import os, sys
import pandas as pd

# make src importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.preprocess import preprocess_data
from features.build_features import build_features

RAW = "data/raw/Telco-Customer-Churn.csv"
OUT = "data/processed/Telco-Churn_processed.csv"

# 1. LOAD RAW
df = pd.read_csv(RAW)

#2. PREPROCESS
df = preprocess_data(df, target_col="Churn")

# 3. ENSURE TARGET IS 0/1 ONLY IF STILL object
if "Churn" in df.columns and df["Churn"].dtype == "object":
    df["Churn"] = df["Churn"].str.strip().map({"No": 0, "Yes": 1}).astype("Int64")

# Need sanity check
assert df["Churn"].isna().sum() == 0, "Missing value remained in Churn after preprocessing."
assert set(df["Churn"].unique()) <= {0, 1}, "Churn not 0/1 after preprocess"

# 4. FEATURES
df_processed = build_features(df, target_col="Churn")

# 5. SAVING
os.makedirs(os.path.dirname(OUT), exist_ok=True)
df_processed.to_csv(OUT, index=False)
print(f"Processed dataset saved to {OUT} | Shape: {df_processed.shape}")

