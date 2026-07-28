import os
import pandas as pd
import sys

sys.path.append(os.path.abspath("src"))  # make sure python can find src package

from data.load_data import load_data
from data.preprocess import preprocess_data
from features.build_features import build_features
from models.tune import tune_model
from models.train import train_model

# CONFIG
DATA_PATH = "C:\\Users\\50053532\\OneDrive - CDS\\Desktop\\Telco_Costumer_Churn\\data\\raw\\Telco-Customer-Churn.csv"
TARGET_COL = "Churn"
THRESHOLD = 0.4

def main():
    print(" PHASE 2 TESTING: Data Prep -> Hyperparameter Tuning -> Model Training")

    # 1. Prepare data (Load -> Preprocess -> Build Features)
    print("\n[STEP 1] Preparing features for modeling...")
    df_raw = load_data(DATA_PATH)
    df_clean = preprocess_data(df_raw, target_col=TARGET_COL)
    df_features = build_features(df_clean, target_col=TARGET_COL)
    print(f"Features ready. Dataset shape: {df_features.shape}")

    # Separate X and y
    X = df_features.drop(columns=[TARGET_COL])
    y = df_features[TARGET_COL]

    # 2. Hyperparameter Tuning with Optuna
    print(f"\n[STEP 2] Running hyperparameter tuning with Optuna (Threshold {THRESHOLD})...")
    best_params = tune_model(X, y, threshold=THRESHOLD, n_trials=30)
    print(f"Best parameters found: {best_params}")

    # 3. Train Model and log with MLflow using best parameters from Optuna
    print(f"\n[STEP 3] Training XGBoost model & logging to MLflow (Threshold {THRESHOLD})...")
    train_model(df_features, target_col=TARGET_COL, params=best_params, threshold=THRESHOLD)

    print("\n PIPELINE PHASE 2 COMPLETED SUCCESSFULLY!!")

if __name__ == "__main__":
    main()
