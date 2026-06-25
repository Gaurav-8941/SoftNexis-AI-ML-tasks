from pathlib import Path

from src.ai_ml_task import train_and_evaluate


def test_training_pipeline_delivers_strong_accuracy():
    result = train_and_evaluate()

    assert result["accuracy"] >= 0.8
    assert Path(result["model_path"]).exists()
