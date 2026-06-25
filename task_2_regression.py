from __future__ import annotations

import json
from pathlib import Path

from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "regression_model.joblib"


def train_regression_model() -> dict:
    data = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.25,
        random_state=42,
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    score = r2_score(y_test, predictions)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(model, MODEL_PATH)

    result = {
        "r2_score": float(score),
        "model_path": str(MODEL_PATH),
    }
    with MODEL_PATH.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result
