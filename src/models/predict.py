
import json

import joblib
import pandas as pd

from src.config import MODEL_DIR


def predict_churn(
    customer_data: pd.DataFrame,
    threshold: float | None = None,
) -> pd.DataFrame:
    """
    Predict churn probabilities and labels for one or more customers.

    If no threshold is provided, use the threshold selected during
    validation and saved in best_threshold.json.
    """

    model_path = MODEL_DIR / "best_model.joblib"
    threshold_path = MODEL_DIR / "best_threshold.json"

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Train the model first."
        )

    if threshold is None:
        if not threshold_path.exists():
            raise FileNotFoundError(
                "Threshold configuration not found. "
                "Run the evaluation script first."
            )

        with open(threshold_path, "r", encoding="utf-8") as file:
            threshold_config = json.load(file)

        threshold = threshold_config["threshold"]

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    model = joblib.load(model_path)

    probabilities = model.predict_proba(customer_data)[:, 1]

    results = pd.DataFrame(
        {
            "churn_probability": probabilities,
            "predicted_churn": probabilities >= threshold,
        },
        index=customer_data.index,
    )

    return results
