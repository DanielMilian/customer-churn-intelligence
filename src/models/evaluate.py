
import json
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
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split

from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ROOT_DIR
from src.preprocessing.features import split_features_target


THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70,
]


def main():

    data_path = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    model_path = MODEL_DIR / "best_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            "Best model not found. Run model training first."
        )

    # Load dataset.
    df = pd.read_csv(data_path)
    X, y = split_features_target(df)

    # Recreate exactly the same splits used during training.
    X_development, X_test, y_development, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=42,
        stratify=y_development,
    )

    print("\nDATA SPLIT")
    print("----------")
    print(f"Training samples:   {len(X_train)}")
    print(f"Validation samples: {len(X_validation)}")
    print(f"Testing samples:    {len(X_test)}")

    model = joblib.load(model_path)

    # Obtain validation probabilities.
    validation_probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    # Compare thresholds using validation data only.
    threshold_results = []

    print("\nVALIDATION THRESHOLD COMPARISON")
    print("--------------------------------")
    print(
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
    )

    for threshold in THRESHOLDS:

        predictions = (
            validation_probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_validation, predictions, zero_division=0
        )

        recall = recall_score(
            y_validation, predictions, zero_division=0
        )

        f1 = f1_score(
            y_validation, predictions, zero_division=0
        )

        threshold_results.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

        print(
            f"{threshold:<12.2f}"
            f"{precision:<12.4f}"
            f"{recall:<12.4f}"
            f"{f1:<12.4f}"
        )

    # Select the threshold with the highest validation F1.
    best_result = max(
        threshold_results,
        key=lambda result: result["f1"],
    )

    best_threshold = best_result["threshold"]

    print("\nSELECTED THRESHOLD")
    print("------------------")
    print(f"Threshold: {best_threshold:.2f}")
    print(f"Validation F1: {best_result['f1']:.4f}")
    print(f"Validation precision: {best_result['precision']:.4f}")
    print(f"Validation recall: {best_result['recall']:.4f}")

    # Save selected threshold for future predictions.
    threshold_path = MODEL_DIR / "best_threshold.json"

    with open(threshold_path, "w") as file:
        json.dump(
            {"threshold": best_threshold},
            file,
            indent=4,
        )

    print(f"Saved threshold to: {threshold_path}")

    # Final evaluation on untouched test data.
    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    print("\nFINAL TEST CLASSIFICATION REPORT")
    print("--------------------------------")
    print(f"Threshold: {best_threshold:.2f}")

    print(
        classification_report(
            y_test,
            test_predictions,
            target_names=["Stayed", "Churned"],
            zero_division=0,
        )
    )

    test_roc_auc = roc_auc_score(
        y_test,
        test_probabilities,
    )

    print(f"Test ROC-AUC: {test_roc_auc:.4f}")

    # Save evaluation charts.
    output_dir = ROOT_DIR / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Confusion matrix.
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_predictions,
        display_labels=["Stayed", "Churned"],
        cmap="Blues",
        ax=ax,
    )

    ax.set_title(
        f"Customer Churn Confusion Matrix "
        f"(Threshold = {best_threshold:.2f})"
    )

    plt.tight_layout()
    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=150,
    )
    plt.close()

    # ROC curve.
    fig, ax = plt.subplots(figsize=(7, 5))

    RocCurveDisplay.from_predictions(
        y_test,
        test_probabilities,
        ax=ax,
        name="Selected Model",
    )

    ax.set_title("Customer Churn ROC Curve")

    plt.tight_layout()
    plt.savefig(
        output_dir / "roc_curve.png",
        dpi=150,
    )
    plt.close()

    print("\nEvaluation charts saved to:", output_dir)
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
