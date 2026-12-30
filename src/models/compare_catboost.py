

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ROOT_DIR
from src.preprocessing.features import split_features_target


THRESHOLD = 0.50


def evaluate_model(model, X, y, model_name):

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    return {
        "model": model_name,
        "threshold": THRESHOLD,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, probabilities),
        "pr_auc": average_precision_score(y, probabilities),
    }


def main():

    baseline_path = MODEL_DIR / "catboost.joblib"
    candidate_path = MODEL_DIR / "catboost_tuned_candidate.joblib"

    for path in [baseline_path, candidate_path]:
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")

    # Recreate the same training/validation split.
    df = pd.read_csv(
        PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    )

    X, y = split_features_target(df)

    X_development, _, y_development, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    _, X_validation, _, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=42,
        stratify=y_development,
    )

    print(f"\nValidation samples: {len(X_validation)}")
    print(f"Classification threshold: {THRESHOLD:.2f}")

    baseline = joblib.load(baseline_path)
    candidate = joblib.load(candidate_path)

    results = [
        evaluate_model(
            baseline,
            X_validation,
            y_validation,
            "CatBoost baseline",
        ),
        evaluate_model(
            candidate,
            X_validation,
            y_validation,
            "CatBoost Optuna",
        ),
    ]

    results_df = pd.DataFrame(results)

    print("\nVALIDATION COMPARISON")
    print("---------------------")
    print(results_df.to_string(index=False, float_format="%.4f"))

    # Save the comparison report.
    reports_dir = ROOT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_path = reports_dir / "catboost_validation_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print(f"\nComparison saved to: {output_path}")

    # Show the difference in each metric.
    print("\nOPTUNA IMPROVEMENT")
    print("------------------")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]:
        difference = results[1][metric] - results[0][metric]
        print(f"{metric}: {difference:+.4f}")

    if results[1]["roc_auc"] > results[0]["roc_auc"]:
        print("\nOptuna candidate has higher validation ROC-AUC.")
    else:
        print("\nBaseline has equal or higher validation ROC-AUC.")


if __name__ == "__main__":
    main()
