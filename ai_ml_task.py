from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "model.joblib"
def train_and_evaluate() -> dict:
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.25,
        random_state=42,
        stratify=iris.target,
    )

    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=150, random_state=42),
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(model, MODEL_PATH)

    result = {
        "accuracy": float(accuracy),
        "model_path": str(MODEL_PATH),
        "class_names": iris.target_names.tolist(),
    }

    with MODEL_PATH.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    return result


if __name__ == "__main__":
    print(json.dumps(train_and_evaluate(), indent=2))
