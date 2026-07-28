import mlflow
import mlflow.xgboost
import mlflow.data
import numpy as np
import pandas as pd
import time
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, classification_report
)

def train_model(df: pd.DataFrame, target_col: str, params: dict | None = None, threshold: float = 0.4, run_name: str | None = None):
    """
    Trains an XGBoost model and logs metrics, parameters, and model to MLflow.

    Args:
        df (pd.DataFrame): Feature dataset.
        target_col (str): Name of the target column.
        params (dict, optional): Hyperparameters for XGBoost.
        threshold (float): Classification decision threshold (default: 0.4).
        run_name (str, optional): Custom display name for the MLflow run (e.g. "Esperimento_1").
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Split into train and test sets with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Class imbalance weighting
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # Combine default parameters with passed params
    model_params = {
        "n_estimators": 300,
        "learning_rate": 0.1,
        "max_depth": 6,
        "random_state": 42,
        "n_jobs": -1,
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "logloss"
    }

    if params:
        model_params.update(params)
        model_params["scale_pos_weight"] = scale_pos_weight
        model_params["random_state"] = 42
        model_params["n_jobs"] = -1
        model_params["eval_metric"] = "logloss"

    # Set or create MLflow experiment
    exp_name = "Telco_Churn"
    mlflow.set_experiment(exp_name)

    # Automatically generate sequential run name if not provided (e.g. Esperimento_1, Esperimento_2)
    if run_name is None:
        client = mlflow.tracking.MlflowClient()
        exp = client.get_experiment_by_name(exp_name)
        if exp:
            existing_runs = client.search_runs(experiment_ids=[exp.experiment_id])
            run_number = len(existing_runs) + 1
        else:
            run_number = 1
        run_name = f"Esperimento_{run_number}"

    # Start MLflow run to trace training and evaluation
    with mlflow.start_run(run_name=run_name):
        # Train the model with timing
        start_train = time.time()
        model = XGBClassifier(**model_params)
        model.fit(X_train, y_train)
        train_time = time.time() - start_train

        # Predict probabilities and apply custom decision threshold
        start_pred = time.time()
        proba = model.predict_proba(X_test)[:, 1]
        y_pred = np.where(proba >= threshold, 1, 0)  # type: ignore
        pred_time = time.time() - start_pred

        # Calculate metrics using .values for clean type checking
        y_true = y_test.values
        accuracy = accuracy_score(y_true, y_pred)  # type: ignore
        precision = precision_score(y_true, y_pred, pos_label=1)  # type: ignore
        recall = recall_score(y_true, y_pred, pos_label=1)  # type: ignore
        f1 = f1_score(y_true, y_pred, pos_label=1)  # type: ignore
        auc = roc_auc_score(y_true, proba)  # type: ignore

        # Log parameters, threshold, metrics, and model to MLflow
        mlflow.log_params(model_params)
        mlflow.log_param("threshold", threshold)
        mlflow.log_metric("train_time", train_time)
        mlflow.log_metric("pred_time", pred_time)
        mlflow.log_metric("accuracy", float(accuracy))
        mlflow.log_metric("precision", float(precision))
        mlflow.log_metric("recall", float(recall))
        mlflow.log_metric("f1", float(f1))
        mlflow.log_metric("roc_auc", float(auc))

        mlflow.xgboost.log_model(model, "model")

        # Log training dataset to MLflow
        df_train = df.loc[X_train.index]
        dataset = mlflow.data.from_pandas(df_train, targets=target_col)  # type: ignore
        mlflow.log_input(dataset, context="training")

    # Print results at the end of training
    print(f"\nModel Trained! (Decision Threshold: {threshold})")
    print(f"Accuracy: {accuracy:.4f} | Recall: {recall:.4f} | Precision: {precision:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=3)) # type: ignore 
    return model