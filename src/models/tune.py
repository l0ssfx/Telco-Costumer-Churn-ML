import optuna
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score

def tune_model(X: pd.DataFrame, y: pd.Series, threshold: float = 0.4, n_trials: int = 30):
    """
    Hyperparameter tuning with Optuna optimizing for Recall at a custom decision threshold.

    Args:
        X (pd.DataFrame): Features.
        y (pd.Series): Target.
        threshold (float): Decision threshold for classification (default: 0.4).
        n_trials (int): Number of Optuna optimization trials (default: 30).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "max_depth": trial.suggest_int("max_depth", 3, 5),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 0, 10),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
            "random_state": 42,
            "n_jobs": -1,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "logloss"
        }

        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        y_pred = np.where(proba >= threshold, 1, 0)  # type: ignore
        return float(recall_score(y_test.values, y_pred, pos_label=1)) # type: ignore

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    print("Best Params:", study.best_params)
    print(f"Best Recall (Threshold {threshold}):", study.best_value)
    return study.best_params

    