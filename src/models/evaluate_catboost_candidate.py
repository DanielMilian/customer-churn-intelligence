
import json
import joblib
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split

from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ROOT_DIR
from src.preprocessing.features import split_features_target


def main():

    model_path = MODEL_DIR / "best_model.joblib"
    threshold_path = MODEL_DIR / "best_threshold.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not threshold_path.exists():
        raise FileNotFoundError(f"Threshold not found: {threshold_path}")

    # Load the promoted model and its existing threshold.
    model = joblib.load(model_path)

    with open(threshold_path, "r", encoding="utf-8") as file:
        threshold = json.load(file)["threshold"]

    # Recreate the original 60/20/20 split.
    df = pd.read_csv(
        PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    )

    X, y = split_features_target(df)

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

    print("\nFINAL MODEL EVALUATION")
    print("----------------------")
    print(f"Model: {model.named_steps['classifier'].__class__.__name__}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Test samples: {len(X_test)}")

    # Generate predictions using the already-selected threshold.
    test_probabilities = model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)

    test_metrics = {
        "model": "CatBoost Optuna",
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, test_predictions),
        "precision": precision_score(y_test, test_predictions, zero_division=0),
        "recall": recall_score(y_test, test_predictions, zero_division=0),
        "f1": f1_score(y_test, test_predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, test_probabilities),
        "pr_auc": average_precision_score(y_test, test_probabilities),
    }

    print("\nTEST METRICS")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value}")

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            test_predictions,
            target_names=["Stayed", "Churned"],
            zero_division=0,
        )
    )

    # Save evaluation artefacts.
    reports_dir = ROOT_DIR / "reports"
    figures_dir = reports_dir / "figures"

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    with open(
        reports_dir / "catboost_tuned_test_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(test_metrics, file, indent=4)

    matrix = confusion_matrix(y_test, test_predictions)

    pd.DataFrame(
        matrix,
        index=["Actual Stayed", "Actual Churned"],
        columns=["Predicted Stayed", "Predicted Churned"],
    ).to_csv(reports_dir / "catboost_tuned_confusion_matrix.csv")

    # Save test probabilities and labels for reproducible plots.
    pd.DataFrame({
        "actual_churn": y_test.to_numpy(),
        "churn_probability": test_probabilities,
        "predicted_churn": test_predictions,
    }).to_csv(
        reports_dir / "catboost_tuned_test_predictions.csv",
        index=False,
    )

    # Confusion matrix figure.
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Stayed", "Churned"],
    ).plot(
        cmap="Blues",
        ax=ax,
        values_format="d",
    )

    ax.set_title(
        f"CatBoost Optuna Confusion Matrix (Threshold = {threshold:.2f})"
    )

    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    # ROC curve figure.
    fig, ax = plt.subplots(figsize=(7, 5))

    RocCurveDisplay.from_predictions(
        y_test,
        test_probabilities,
        ax=ax,
        name="CatBoost Optuna",
    )

    ax.set_title("CatBoost Optuna ROC Curve")

    plt.tight_layout()
    plt.savefig(figures_dir / "roc_curve.png", dpi=150)
    plt.close()

    print("\nSaved:")
    print("- reports/catboost_tuned_test_metrics.json")
    print("- reports/catboost_tuned_confusion_matrix.csv")
    print("- reports/catboost_tuned_test_predictions.csv")
    print("- reports/figures/confusion_matrix.png")
    print("- reports/figures/roc_curve.png")


if __name__ == "__main__":
    main()
