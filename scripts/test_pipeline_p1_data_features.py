import os 
import pandas as pd

import sys
sys.path.append(os.path.abspath("src")) #make sure python can find src package

from data.load_data import load_data
from data.preprocess import preprocess_data
from features.build_features import build_features

# CONFIG
DATA_PATH = "C:\\Users\\50053532\\OneDrive - CDS\\Desktop\\Telco_Costumer_Churn\\data\\raw\\Telco-Customer-Churn.csv"
TARGET_COL = "Churn"

def main():
    print(" PHASE 1 TESTING: Load → Preprocess → Build Features")

    # 1. Load data
    print("\n[STEP 1] Loading raw data...")
    df = load_data(DATA_PATH)
    print ("Data loaded. Shape: {df.shape}")
    print(df.head(5))

    # 2. Preprocess 
    print("\n[STEP 2] Preprocessing raw data...")
    df_clean = preprocess_data(df, target_col=TARGET_COL)
    print ("Cleaned data shape: {df_clean.shape}")
    print (f"Target distribution:\n{df_clean[TARGET_COL].value_counts()}")
    print(df_clean.head(5))
    
    # 3. Build feautures
    print("\n[STEP 3] Building features...")
    df_features = build_features(df_clean, target_col=TARGET_COL)
    print ("Feature engineering shape: {df_features.shape}")
    print (f"Target distribution:\n{df_features[TARGET_COL].value_counts()}")
    print(df_features.head(5))

    print("\n PIPELIN PHASE 1 IS COMPLETED SUCCESFULLY!!")
    
if __name__ == "__main__":
    main()


    
    

    
