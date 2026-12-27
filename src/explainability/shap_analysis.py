import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ROOT_DIR
from src.preprocessing.features import split_features_target


def main():
    data_path = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    model_path = MODEL_DIR / "best_model.joblib"

    df = pd.read_csv(data_path)
    X, y = split_features_target(df)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = joblib.load(model_path)

    print("Calculating permutation importance...")

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    importance = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    importance = importance.sort_values(
        "importance_mean",
        ascending=False,
    )

    print("\nTOP 10 IMPORTANT FEATURES")
    print("-------------------------")
    print(importance.head(10).to_string(index=False))

    output_dir = ROOT_DIR / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    importance.to_csv(
        ROOT_DIR / "reports" / "feature_importance.csv",
        index=False,
    )

    top_features = importance.head(10).sort_values(
        "importance_mean"
    )

    ax = top_features.plot(
        x="feature",
        y="importance_mean",
        kind="barh",
        legend=False,
        figsize=(9, 6),
        title="Permutation Feature Importance",
    )

    ax.set_xlabel("Mean decrease in ROC-AUC")
    ax.set_ylabel("Feature")

    plt.tight_layout()
    plt.savefig(
        output_dir / "feature_importance.png",
        dpi=150,
    )
    plt.close()

    print("\nFeature importance saved.")


if __name__ == "__main__":
    main()
