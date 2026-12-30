
import joblib
import pandas as pd

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.config import MODEL_DIR, PROCESSED_DATA_DIR
from src.preprocessing.features import split_features_target


THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70,
]


def main():
    data_path = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    model_path = MODEL_DIR / "best_model.joblib"

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    if not model_path.exists():
        raise FileNotFoundError(
            "Best model not found. Run model training first."
        )

    # Load data and recreate the original development split.
    df = pd.read_csv(data_path)
    X, y = split_features_target(df)

    X_development, _, y_development, _ = train_test_split(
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
    print("Final test set:     Excluded")

    model = joblib.load(model_path)

    # Calculate validation probabilities once.
    validation_probabilities = model.predict_proba(
        X_validation
    )[:, 1]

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
            y_validation,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0,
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

    best_result = max(
        threshold_results,
        key=lambda result: result["f1"],
    )

    print("\nBEST VALIDATION THRESHOLD")
    print("-------------------------")
    print(f"Threshold:  {best_result['threshold']:.2f}")
    print(f"F1:         {best_result['f1']:.4f}")
    print(f"Precision:  {best_result['precision']:.4f}")
    print(f"Recall:     {best_result['recall']:.4f}")

    # Show production threshold without changing it.
    threshold_path = MODEL_DIR / "best_threshold.json"

    if threshold_path.exists():
        import json

        with open(threshold_path, "r", encoding="utf-8") as file:
            production_threshold = json.load(file)["threshold"]

        print("\nACTIVE PRODUCTION THRESHOLD")
        print("---------------------------")
        print(f"Threshold: {production_threshold:.2f}")
        print("Production configuration was not modified.")
    else:
        print("\nNo production threshold configuration found.")

    # Save exploratory results separately.
    reports_dir = MODEL_DIR.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    results_path = reports_dir / "threshold_comparison.csv"

    pd.DataFrame(threshold_results).to_csv(
        results_path,
        index=False,
    )

    print(f"\nValidation results saved to: {results_path}")
    print("\nValidation threshold comparison complete!")


if __name__ == "__main__":
    main()
