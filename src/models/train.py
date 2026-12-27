import joblib
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_DIR, PROCESSED_DATA_DIR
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
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def main():
    
    fitted_models = {}

    data_path = (
        PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
    )

    df = pd.read_csv(data_path)

    X, y = split_features_target(df)

    numerical_features, categorical_features = (
        get_feature_types(X)
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features,
    )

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
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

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
    
        fitted_models[name] = pipeline

        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test,
        )

        results[name] = metrics

        print(f"\n{name.upper()} RESULTS")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(pipeline, model_path)

    best_model_name = max(
        results,
        key=lambda name: results[name]["roc_auc"],
    )

    best_model = fitted_models[best_model_name]

    best_model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(best_model, best_model_path)

    print(f"\nBest model: {best_model_name}")
    print(f"Saved best model to: {best_model_path}")
    print("\nTraining complete!")

if __name__ == "__main__":
    main()
