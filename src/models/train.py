
import joblib
import pandas as pd

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ROOT_DIR
from src.preprocessing.features import (
    split_features_target,
    get_feature_types,
)


def build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


def evaluate_model(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict:

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "pr_auc": average_precision_score(y, probabilities),
    }


def main():

    data_path = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    df = pd.read_csv(data_path)

    X, y = split_features_target(df)

    numerical_features, categorical_features = get_feature_types(X)

    # 60% training, 20% validation, 20% testing.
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

    # Calculate class imbalance using training data only.
    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    scale_pos_weight = negative_count / positive_count

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),

        "xgboost": XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        ),

        "lightgbm": LGBMClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        ),

        "catboost": CatBoostClassifier(
            iterations=400,
            depth=4,
            learning_rate=0.05,
            auto_class_weights="Balanced",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    fitted_models = {}
    results = []

    for name, classifier in models.items():

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(
                numerical_features,
                categorical_features,
            )),
            ("classifier", classifier),
        ])

        print(f"\nTraining {name}...")

        pipeline.fit(X_train, y_train)

        # Model selection uses validation data only.
        metrics = evaluate_model(
            pipeline,
            X_validation,
            y_validation,
        )

        fitted_models[name] = pipeline

        result = {"model": name, **metrics}
        results.append(result)

        print(f"\n{name.upper()} VALIDATION RESULTS")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(pipeline, model_path)

    # Save validation comparison.
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="roc_auc",
        ascending=False,
    )

    reports_dir = ROOT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = reports_dir / "model_comparison.csv"
    results_df.to_csv(comparison_path, index=False)

    print("\nMODEL COMPARISON")
    print("----------------")
    print(results_df.to_string(index=False))

    print(f"\nSaved comparison to: {comparison_path}")

    # Select the best model using validation ROC-AUC.
    best_model_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_model_name]

    best_model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(best_model, best_model_path)

    print("\nMODEL SELECTION")
    print("---------------")
    print(f"Best model: {best_model_name}")
    print(
        f"Validation ROC-AUC: "
        f"{results_df.iloc[0]['roc_auc']:.4f}"
    )
    print(f"Saved best model to: {best_model_path}")

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
