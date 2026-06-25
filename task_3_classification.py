from __future__ import annotations

import json
from pathlib import Path

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "classification_model.joblib"


def train_classification_model() -> dict:
    data = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.25,
        random_state=42,
        stratify=data.target,
    )

    model = RandomForestClassifier(n_estimators=80, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    score = accuracy_score(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(model, MODEL_PATH)

    result = {
        "accuracy": float(score),
        "model_path": str(MODEL_PATH),
        "class_names": data.target_names.tolist(),
    }
    with MODEL_PATH.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result
