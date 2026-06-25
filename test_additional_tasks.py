from src.task_2_regression import train_regression_model
from src.task_3_classification import train_classification_model
from src.task_4_clustering import train_clustering_model
from src.task_5_dimensionality_reduction import train_pca_model
from src.task_6_model_selection import train_model_selection_model


def test_regression_model_has_good_score():
    result = train_regression_model()
    assert result["r2_score"] > 0.3


def test_classification_model_has_good_accuracy():
    result = train_classification_model()
    assert result["accuracy"] > 0.85


def test_clustering_model_has_good_silhouette_score():
    result = train_clustering_model()
    assert result["silhouette_score"] > 0.3


def test_pca_model_keeps_enough_variance():
    result = train_pca_model()
    assert result["explained_variance_ratio"] > 0.8


def test_model_selection_model_chooses_strong_classifier():
    result = train_model_selection_model()
    assert result["best_accuracy"] > 0.9
