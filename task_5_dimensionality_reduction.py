from __future__ import annotations

import json
from pathlib import Path

from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "pca_model.joblib"


def train_pca_model() -> dict:
    data = load_wine()
    X = StandardScaler().fit_transform(data.data)

    model = PCA(n_components=0.95, random_state=42)
    transformed = model.fit_transform(X)
    ratio = float(model.explained_variance_ratio_.sum())

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(model, MODEL_PATH)

    result = {
        "explained_variance_ratio": ratio,
        "model_path": str(MODEL_PATH),
        "reduced_shape": list(transformed.shape),
    }
    with MODEL_PATH.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result
