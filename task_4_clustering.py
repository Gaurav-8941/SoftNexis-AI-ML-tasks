from __future__ import annotations

import json
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "clustering_model.joblib"


def train_clustering_model() -> dict:
    data = load_iris()
    X = StandardScaler().fit_transform(data.data)

    model = KMeans(n_clusters=3, n_init=10, random_state=42)
    labels = model.fit_predict(X)
    score = silhouette_score(X, labels)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(model, MODEL_PATH)

    result = {
        "silhouette_score": float(score),
        "model_path": str(MODEL_PATH),
        "cluster_count": 3,
    }
    with MODEL_PATH.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result
