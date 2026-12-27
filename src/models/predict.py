import joblib
import pandas as pd

from src.config import MODEL_DIR


def predict_churn(
    customer_data: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Predict churn probability for one or more customers.
    """

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    model_path = MODEL_DIR / "best_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Train the model first."
        )

    model = joblib.load(model_path)

    probabilities = model.predict_proba(customer_data)[:, 1]

    results = pd.DataFrame({
        "churn_probability": probabilities,
        "predicted_churn": probabilities >= threshold,
    }, index=customer_data.index)

    return results
