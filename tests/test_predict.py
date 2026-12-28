import json

import numpy as np
import pandas as pd
import pytest

from src.models import predict


class DummyModel:
    def predict_proba(self, customer_data):
        return np.array([
            [0.8, 0.2],
            [0.3, 0.7],
            [0.1, 0.9],
        ])


@pytest.fixture
def prediction_setup(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    (model_dir / "best_model.joblib").touch()

    monkeypatch.setattr(predict, "MODEL_DIR", model_dir)
    monkeypatch.setattr(
        predict.joblib,
        "load",
        lambda path: DummyModel(),
    )

    customer_data = pd.DataFrame(
        {"feature": [1, 2, 3]},
        index=[10, 20, 30],
    )

    return model_dir, customer_data


def test_predict_churn_returns_probabilities_and_labels(prediction_setup):
    _, customer_data = prediction_setup

    results = predict.predict_churn(
        customer_data,
        threshold=0.6,
    )

    assert results["churn_probability"].tolist() == [0.2, 0.7, 0.9]
    assert results["predicted_churn"].tolist() == [False, True, True]
    assert results.index.tolist() == [10, 20, 30]


def test_predict_churn_loads_saved_threshold(prediction_setup):
    model_dir, customer_data = prediction_setup

    with open(
        model_dir / "best_threshold.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump({"threshold": 0.8}, file)

    results = predict.predict_churn(customer_data)

    assert results["predicted_churn"].tolist() == [False, False, True]


def test_predict_churn_rejects_invalid_threshold(prediction_setup):
    _, customer_data = prediction_setup

    with pytest.raises(ValueError, match="Threshold must be between 0 and 1"):
        predict.predict_churn(customer_data, threshold=1.5)


def test_predict_churn_rejects_missing_model(tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "MODEL_DIR", tmp_path)

    customer_data = pd.DataFrame({"feature": [1]})

    with pytest.raises(FileNotFoundError, match="Model not found"):
        predict.predict_churn(customer_data, threshold=0.5)


def test_predict_churn_rejects_missing_threshold(prediction_setup):
    model_dir, customer_data = prediction_setup
    (model_dir / "best_threshold.json").unlink(missing_ok=True)

    with pytest.raises(
        FileNotFoundError,
        match="Threshold configuration not found",
    ):
        predict.predict_churn(customer_data)
