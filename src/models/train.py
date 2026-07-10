import mlflow
import pandas as pd
import mlflow.xgboost
import mlflow.data
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import recall_score

def train_model(df: pd.DataFrame, target_col: str):
    """
    Trains an XGBoost model and logs with MLflow.

    Args:
        df (pd.DataFrame): Feature dataset.
        target_col (str): Name of the target column.
    """
    # Separate X and y using target_col
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize XGBClassifier with specified parameters
    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss"
    )

    # Start MLflow run to trace training and evaluation
    with mlflow.start_run():
        # Train the model
        model.fit(X_train, y_train)

        # Calculate metrics on the test set
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)

        # Log parameters, metrics, and model to MLflow
        mlflow.log_param("n_estimators", 300)
        mlflow.log_metric("accuracy", float(accuracy))
        mlflow.log_metric("recall", float(recall))
        mlflow.xgboost.log_model(model, "model")

        # Log training dataset to MLflow
        df_train = df.loc[X_train.index]
        dataset = mlflow.data.from_pandas(df_train, targets=target_col)  # type: ignore
        mlflow.log_input(dataset, context="training")


    # Print results at the end of training
    print(f"Model Trained! Accuracy: {accuracy:.4f}, Recall: {recall:.4f}")

    