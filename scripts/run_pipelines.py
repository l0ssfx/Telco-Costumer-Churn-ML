#!/usr/bin/env python3

"""
Sequentally run: load -> validate -> preprocess -> feature engeneering
"""

import os
import sys
import time
import argparse
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, precision_score, recall_score, f1_score, roc_auc_score)
from xgboost import XGBClassifier

from pathlib import Path

# FIX IMPORT PATH FOR MODULES
# Allows imports from src/ directory structure
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Modules from src
from data.load_data import load_data
from data.preprocess import preprocess_data
from features.build_features import build_features
from utils.validate_data import validate_telco_data


def main(args):
    """
    Main trianing pipelino to orchestrate ML workflow
    """

    # MLFlow traking experiments: configure local file tracking (not server)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    mlruns_path = args.mlflow_uri or Path(project_root, "mlruns").as_uri() # local file tracking
    mlflow.set_tracking_uri(mlruns_path) # create mlruns folder for tracking
    mlflow.set_experiment(args.experiment)


    # MlFlow Run
    with mlflow.start_run():
        # Loh hyperparams and configurtation
        mlflow.log_param("model", "xgboost")
        mlflow.log_param("threshold", args.threshold)
        mlflow.log_param("test_size", args.test_size)

        #1. DATA LOADING E VALIDATION
        print("Loading data...")
        df = load_data(args.input) 
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        # DATA QUALITY VALIDATION
        print("Validating data quality with Great Expectations...")
        is_valid, failed = validate_telco_data(df)
        mlflow.log_metric("data quality ok", int(is_valid))

        if not is_valid:
            # lof validation failure for debugging
            import json
            mlflow.log_text(json.dumps(failed, indent=2), artifact_file="failed_expectations.json")
            raise ValueError(f"Data quality check failed. Issues: {failed}")
        else:
            print("Data validation passed. Logged to MLflow.")

        
        # 2. DATA PREPROCESSING
        print("Preprocessing data...")
        df = preprocess_data(df)

        processed_path = os.path.join(project_root, "data", "processed", "Telco-Churn_processed.csv")
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        df.to_csv(processed_path, index=False)
        print(f"Processed dataset saved to {processed_path} | Shape: {df.shape}")

        # 3. FEATURE ENGINEERING
        print("Building features...")
        target = args.target
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in the dataset")

        df_enc = build_features(df, target_col = target)

        #convert bools to integer for XGB compatibility
        for c in df_enc.select_dtypes(include="bool").columns:
            df_enc[c] = df_enc[c].astype(int)
        print(f"Feature engineering completed: {df_enc.shape[1]} features")

        # Metadata saving for Serving Consistency: ensure serving pipeline uses exact same feature in exact same order
        import json, joblib
        artifacts_dir = os.path.join(project_root, "artifacts")
        os.makedirs(artifacts_dir, exist_ok=True)

        # Get fetaures beside target
        feature_cols = list(df_enc.drop(columns=[target]).columns)

        # Save locally for development serving
        with open(os.path.join(artifacts_dir, "feature_columns.json"), "w") as f:
            json.dump(feature_cols, f)

        # Log to MLflow for production serving 
        mlflow.log_text("\n".join(feature_cols), artifact_file="feature_columns.txt")


        # Save preprocessed artifacts for serving pipeline: ensure training and serving use identical transformation
        preprocessing_artifact = {
            "feature_columns": feature_cols,  # Exact feature order
            "target": target                  # Target column name
        }
        joblib.dump(preprocessing_artifact, os.path.join(artifacts_dir, "preprocessing.pkl"))
        mlflow.log_artifact(os.path.join(artifacts_dir, "preprocessing.pkl"))
        print(f"Saved {len(feature_cols)} feature columns for serving consistency")

        # 4. TRAINING \ TEST SPLIT
        print("Spliting data into training and testing sets...")
        
        X = df_enc.drop(columns=[target])
        y = df_enc[target]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X,y,
            test_size = args.test_size,  # 20% default
            stratify = y,  #for class balance
            random_state = 42
        )
        
         
        print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples") 
        
        
        # Need to overpass imbalance in favor of minority class (churners)
        scale_pos_weight = sum(y_train ==0) / sum(y_train ==1)
        print(f"Class imbalance ratio: {scale_pos_weight:.2f} (applied to positive class)")

        # 5. MODEL TRAINING WITH OPTIMIZED HYPERPARAMS
        print("Training the beast XGBoost model...")

        model = XGBClassifier(
            n_estimators = 301,
            max_depth = 7,
            learning_rate = 0.034,
            subsample = 0.95,
            colsample_bytree = 0.98,
            n_jobs = -1,
            random_state = 42,
            eval_metric = "logloss",
            scale_pos_weight = scale_pos_weight
        )

        # Training model with tracking Time
        t0 = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - t0
        mlflow.log_metric("training_time", training_time)
        print(f"Model trained in {training_time:.2f} seconds")


        # 6. EVALUATION
        print("Evaluating model performance...")
        
        # Prediction and track inference time 
        t1 = time.time()
        proba = model.predict_proba(X_test)[:,1] # probability of churn (class 1)

        # Classification threshold 0.35 optimized for churn detection
        # Lower value is more sensitive for churn (higher call, less precision)

        y_pred = (proba >= args.threshold).astype(int)
        pred_time = time.time() - t1
        mlflow.log_metric("inference_time", pred_time)

       
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, proba) # type: ignore

        # Evalation metrics loggin to mlflow
        mlflow.log_metric("precision", float(precision))
        mlflow.log_metric("recall", float(recall))
        mlflow.log_metric("f1", float(f1))
        mlflow.log_metric("roc_auc", float(roc_auc))
        
        print(f"Model Performance:")
        print(f"Precision: {precision:.3f} | Recall: {recall:.3f}")
        print(f"F1 Score: {f1:.3f} | ROC AUC: {roc_auc:.3f}")

        # 7. MODEL SERIALIZATION AND LOGGING
        print("Saving trained model for inferencce in MLFlow...")

        mlflow.sklearn.log_model(
            model,
            artifact_path = "model"
        )
    
        print("Model saved to MLflow for serving pipeline")

        # Final Performance Summary
        print(f"\n Performance Summary:")
        print(f"Training time: {training_time:.2f}s")
        print(f"Inference time: {pred_time:.4f}s")
        print(f"Samples per second: {len(X_test)/pred_time:.0f}")
        
        print(f"\n Detailed Classification Report:")
        print(classification_report(y_test, y_pred, digits=3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run churn pipeline with XGBoost + MLflow")
    p.add_argument("--input", type=str, required=True,
                   help="path to CSV (e.g., data/raw/Telco-Customer-Churn.csv)")
    p.add_argument("--target", type=str, default="Churn")
    p.add_argument("--threshold", type=float, default=0.35)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--experiment", type=str, default="Telco Churn")
    p.add_argument("--mlflow_uri", type=str, default=None,
                    help="override MLflow tracking URI, else uses project_root/mlruns")

    args = p.parse_args()
    main(args)

"""
# Use this below to run the pipeline:

python scripts/run_pipeline.py  \
    --input data/raw/Telco-Customer-Churn.csv \
    --target Churn
"""
    