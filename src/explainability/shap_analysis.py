
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ROOT_DIR
from src.preprocessing.features import split_features_target


def to_dense(matrix):
    """Convert sparse matrices to dense arrays when necessary."""
    if hasattr(matrix, "toarray"):
        return matrix.toarray()

    return matrix


def create_data_splits(X, y):
    """
    Recreate the same stratified 60/20/20 split used during training.

    Returns:
        X_train:      60% training features
        X_validation: 20% validation features
        y_train:      60% training targets
        y_validation: 20% validation targets

    The final 20% test set is intentionally excluded.
    """

    # First split: 80% development, 20% final test
    X_development, _, y_development, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Second split: 75% of development for training,
    # 25% for validation (60% and 20% of the full dataset).
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=42,
        stratify=y_development,
    )

    return X_train, X_validation, y_train, y_validation


def main():
    data_path = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    model_path = MODEL_DIR / "best_model.joblib"

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    df = pd.read_csv(data_path)
    X, y = split_features_target(df)

    X_train, X_validation, y_train, y_validation = create_data_splits(X, y)

    model = joblib.load(model_path)

    output_dir = ROOT_DIR / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. PERMUTATION FEATURE IMPORTANCE
    # --------------------------------------------------

    print("\nCalculating permutation importance...")

    result = permutation_importance(
        model,
        X_validation,
        y_validation,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    importance = pd.DataFrame({
        "feature": X_validation.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    importance = importance.sort_values(
        "importance_mean",
        ascending=False,
    )

    print("\nTOP 10 PERMUTATION FEATURES")
    print("---------------------------")
    print(importance.head(10).to_string(index=False))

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
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()

    # --------------------------------------------------
    # 2. SHAP EXPLAINABILITY
    # --------------------------------------------------

    print("\nPreparing data for SHAP...")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Use training customers as the SHAP background dataset.
    background_raw = X_train.sample(
        n=min(1000, len(X_train)),
        random_state=42,
    )

    # Explain a sample of unseen test customers.
    explain_raw = X_validation.sample(
        n=min(500, len(X_validation)),
        random_state=42,
    )

    background = to_dense(preprocessor.transform(background_raw))
    explain_data = to_dense(preprocessor.transform(explain_raw))

    feature_names = preprocessor.get_feature_names_out()

    print(f"Background customers: {len(background)}")
    print(f"Customers explained: {len(explain_data)}")
    print(f"Transformed features: {len(feature_names)}")

    print("\nCalculating SHAP values...")

    if isinstance(classifier, LogisticRegression):
        masker = shap.maskers.Independent(
            background,
            max_samples=len(background),
        )

        explainer = shap.LinearExplainer(classifier, masker)
        shap_explanation = explainer(explain_data)

    elif isinstance(classifier, (
        RandomForestClassifier,
        CatBoostClassifier,
        XGBClassifier,
        LGBMClassifier,
    )):
        explainer = shap.TreeExplainer(classifier)
        shap_explanation = explainer(explain_data)

    else:
        raise TypeError(
            f"Unsupported model for SHAP: {type(classifier).__name__}"
        )

    shap_values = shap_explanation.values

    # SHAP may return a list or a 3D array for classifiers.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    # --------------------------------------------------
    # 3. SHAP FEATURE IMPORTANCE
    # --------------------------------------------------

    shap_importance = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": abs(shap_values).mean(axis=0),
    })

    shap_importance = shap_importance.sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    print("\nTOP 15 SHAP FEATURES")
    print("-------------------")
    print(shap_importance.head(15).to_string(index=False))

    shap_importance.to_csv(
        ROOT_DIR / "reports" / "shap_feature_importance.csv",
        index=False,
    )

    # --------------------------------------------------
    # 4. SHAP BEESWARM PLOT
    # --------------------------------------------------

    print("\nGenerating SHAP beeswarm plot...")

    shap.summary_plot(
        shap_values,
        explain_data,
        feature_names=feature_names,
        max_display=15,
        show=False,
    )

    plt.tight_layout()
    plt.savefig(
        output_dir / "shap_summary.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # --------------------------------------------------
    # 5. SHAP BAR PLOT
    # --------------------------------------------------

    print("Generating SHAP bar plot...")

    shap.summary_plot(
        shap_values,
        explain_data,
        feature_names=feature_names,
        plot_type="bar",
        max_display=15,
        show=False,
    )

    plt.tight_layout()
    plt.savefig(
        output_dir / "shap_bar.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    print("\nExplainability analysis complete!")
    print(f"Figures saved in: {output_dir}")


if __name__ == "__main__":
    main()
