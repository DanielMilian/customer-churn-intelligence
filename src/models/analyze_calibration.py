

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

from src.config import MODEL_DIR, PROCESSED_DATA_DIR
from src.preprocessing.features import split_features_target


CANDIDATES = {
    "CatBoost": "catboost_tuned_cv_candidate.joblib",
    "XGBoost": "xgboost_tuned_cv_candidate.joblib",
    "Logistic Regression": (
        "logistic_regression_tuned_cv_candidate.joblib"
    ),
}

N_BINS = 10
RANDOM_STATE = 42


def main():
    data_path = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    # Recreate the original 60/20/20 stratified split.
    df = pd.read_csv(data_path)
    X, y = split_features_target(df)

    X_development, _, y_development, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    _, X_validation, _, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_development,
    )

    print("\nPROBABILITY CALIBRATION ANALYSIS")
    print("--------------------------------")
    print(f"Validation samples: {len(X_validation)}")
    print("Final test set:     Excluded")

    metrics = []
    curve_data = []

    reports_dir = MODEL_DIR.parent / "reports"
    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    for model_name, filename in CANDIDATES.items():
        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_name} candidate not found: {model_path}"
            )

        model = joblib.load(model_path)
        probabilities = model.predict_proba(X_validation)[:, 1]

        brier = brier_score_loss(y_validation, probabilities)
        loss = log_loss(
            y_validation,
            probabilities,
            labels=[0, 1],
        )

        fraction_positive, mean_predicted = calibration_curve(
            y_validation,
            probabilities,
            n_bins=N_BINS,
            strategy="quantile",
        )

        metrics.append({
            "model": model_name,
            "brier_score": brier,
            "log_loss": loss,
        })

        for bin_number, (mean_probability, observed_rate) in enumerate(
            zip(mean_predicted, fraction_positive),
            start=1,
        ):
            curve_data.append({
                "model": model_name,
                "bin": bin_number,
                "mean_predicted_probability": mean_probability,
                "observed_churn_rate": observed_rate,
            })

        plt.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            label=model_name,
        )

        print(
            f"{model_name:<22}"
            f"Brier: {brier:.4f}  "
            f"Log loss: {loss:.4f}"
        )

    plt.xlabel("Mean predicted churn probability")
    plt.ylabel("Observed churn rate")
    plt.title("Probability Calibration — Validation Set")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    figure_path = figures_dir / "calibration_curves.png"
    plt.savefig(figure_path, dpi=150)
    plt.close()

    metrics_path = reports_dir / "calibration_metrics.csv"
    curves_path = reports_dir / "calibration_curve_data.csv"

    pd.DataFrame(metrics).sort_values(
        "brier_score"
    ).to_csv(metrics_path, index=False)

    pd.DataFrame(curve_data).to_csv(
        curves_path,
        index=False,
    )

    print("\nRESULTS")
    print("-------")
    print(f"Metrics: {metrics_path}")
    print(f"Curve data: {curves_path}")
    print(f"Plot: {figure_path}")
    print("\nCalibration analysis complete.")


if __name__ == "__main__":
    main()
