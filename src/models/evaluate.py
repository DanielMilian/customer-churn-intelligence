import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ROOT_DIR
from src.preprocessing.features import split_features_target


def main():
    data_path = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    model_path = MODEL_DIR / "best_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            "Best model not found. Run model training first."
        )

    df = pd.read_csv(data_path)
    X, y = split_features_target(df)

    # Recreate the same stratified test split used during training.
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = joblib.load(model_path)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nCLASSIFICATION REPORT")
    print("---------------------")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Stayed", "Churned"],
            zero_division=0,
        )
    )

    print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")

    # Create output directory.
    output_dir = ROOT_DIR / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Confusion matrix.
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["Stayed", "Churned"],
        cmap="Blues",
        ax=ax,
    )

    ax.set_title("Customer Churn Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    # ROC curve.
    fig, ax = plt.subplots(figsize=(7, 5))

    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        ax=ax,
        name="Logistic Regression",
    )

    ax.set_title("Customer Churn ROC Curve")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close()

    print("\nEvaluation charts saved to:", output_dir)


if __name__ == "__main__":
    main()
