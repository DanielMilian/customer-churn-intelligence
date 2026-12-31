

import joblib
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ROOT_DIR
from src.preprocessing.features import split_features_target


RANDOM_STATE = 42
THRESHOLD = 0.50


def load_validation_data():
    data_path = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    df = pd.read_csv(data_path)

    X, y = split_features_target(df)

    X_development, _, y_development, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_development,
    )

    return X_validation, y_validation


def main():
    X_validation, y_validation = load_validation_data()

    candidates = {
        "CatBoost": "catboost_tuned_cv_candidate.joblib",
        "XGBoost": "xgboost_tuned_cv_candidate.joblib",
        "Logistic Regression": (
            "logistic_regression_tuned_cv_candidate.joblib"
        ),
    }

    cv_summary_files = {
        "CatBoost": "catboost_cv_summary.csv",
        "XGBoost": "xgboost_cv_summary.csv",
        "Logistic Regression": "logistic_regression_cv_summary.csv",
    }

    results = []

    for model_name, filename in candidates.items():
        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Candidate model not found: {model_path}"
            )

        model = joblib.load(model_path)

        probabilities = model.predict_proba(X_validation)[:, 1]
        predictions = (probabilities >= THRESHOLD).astype(int)

        cv_path = (
            ROOT_DIR / "reports" / cv_summary_files[model_name]
        )
        cv_summary = pd.read_csv(cv_path).iloc[0]

        results.append({
            "model": model_name,
            "cv_roc_auc": cv_summary["best_mean_cv_roc_auc"],
            "cv_std": cv_summary["best_cv_std"],
            "validation_roc_auc": roc_auc_score(
                y_validation, probabilities
            ),
            "validation_pr_auc": average_precision_score(
                y_validation, probabilities
            ),
            "precision_at_0.5": precision_score(
                y_validation, predictions, zero_division=0
            ),
            "recall_at_0.5": recall_score(
                y_validation, predictions, zero_division=0
            ),
            "f1_at_0.5": f1_score(
                y_validation, predictions, zero_division=0
            ),
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "validation_roc_auc",
        ascending=False,
    )

    reports_dir = ROOT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_path = reports_dir / "tuned_model_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print("\nTUNED MODEL COMPARISON")
    print("======================")
    print(f"Validation threshold: {THRESHOLD:.2f}")
    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
