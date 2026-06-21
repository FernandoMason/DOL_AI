import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from src.features import FEATURE_COLS


def train_and_evaluate(df: pd.DataFrame) -> tuple:
    X = df[FEATURE_COLS]
    y = df["target"]

    # Verificar balanceamento de classes no conjunto de treino
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    class_ratio = y_train.value_counts(normalize=True)
    class_weight = "balanced" if class_ratio.min() < 0.4 else None

    # TimeSeriesSplit cross-validation sobre os dados de treino
    tscv = TimeSeriesSplit(n_splits=5)
    model = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight=class_weight
    )

    cv_scores = []
    for train_idx, val_idx in tscv.split(X_train):
        X_cv_train = X_train.iloc[train_idx]
        X_cv_val = X_train.iloc[val_idx]
        y_cv_train = y_train.iloc[train_idx]
        y_cv_val = y_train.iloc[val_idx]
        model.fit(X_cv_train, y_cv_train)
        cv_scores.append(accuracy_score(y_cv_val, model.predict(X_cv_val)))

    # Treino final no conjunto completo de treino
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "cv_accuracy_mean": float(np.mean(cv_scores)),
        "cv_accuracy_std": float(np.std(cv_scores)),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "feature_importance": dict(zip(FEATURE_COLS, model.feature_importances_)),
        "report": classification_report(y_test, y_pred, zero_division=0),
    }

    return model, X_test, y_test, y_pred, metrics
