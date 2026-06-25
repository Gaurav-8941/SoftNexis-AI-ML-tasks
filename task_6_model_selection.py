from __future__ import annotations

import json
from pathlib import Path

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "model_selection_model.joblib"


def train_model_selection_model() -> dict:
    data = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.25,
        random_state=42,
        stratify=data.target,
    )

    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=42),
        ),
        "random_forest": RandomForestClassifier(n_estimators=80, random_state=42),
    }

    best_name = None
    best_accuracy = 0.0
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        score = accuracy_score(y_test, predictions)
        if score > best_accuracy:
            best_accuracy = score
            best_name = name

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(models[best_name], MODEL_PATH)

    result = {
        "best_model": best_name,
        "best_accuracy": float(best_accuracy),
        "model_path": str(MODEL_PATH),
    }
    with MODEL_PATH.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result
