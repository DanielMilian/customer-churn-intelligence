
import json

import joblib
import optuna
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ROOT_DIR
from src.models.train import build_preprocessor
from src.preprocessing.features import (
    split_features_target,
    get_feature_types,
)


RANDOM_STATE = 42
N_TRIALS = 30
N_SPLITS = 5


def load_data():
    """Load cleaned data and recreate the original development split."""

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

    return X_train, X_validation, y_train, y_validation


def build_catboost_pipeline(
    numerical_features,
    categorical_features,
    params,
):
    """Build preprocessing and CatBoost classification pipeline."""

    classifier = CatBoostClassifier(
        **params,
        auto_class_weights="Balanced",
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                numerical_features,
                categorical_features,
            ),
        ),
        ("classifier", classifier),
    ])


def main():

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    X_train, X_validation, y_train, y_validation = load_data()

    numerical_features, categorical_features = get_feature_types(X_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    reports_dir = ROOT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Load the existing CatBoost baseline.
    baseline_path = MODEL_DIR / "catboost.joblib"

    if not baseline_path.exists():
        raise FileNotFoundError(
            f"CatBoost baseline not found: {baseline_path}. "
            "Run src.models.train first."
        )

    baseline_model = joblib.load(baseline_path)

    baseline_probabilities = baseline_model.predict_proba(
        X_validation
    )[:, 1]

    baseline_roc_auc = roc_auc_score(
        y_validation,
        baseline_probabilities,
    )

    print("\nCATBOOST BASELINE")
    print("-----------------")
    print(f"Validation ROC-AUC: {baseline_roc_auc:.4f}")

    # Five-fold stratified cross-validation.
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Optuna objective: maximize mean cross-validation ROC-AUC.
    def objective(trial):

        params = {
            "iterations": trial.suggest_int(
                "iterations", 300, 1000, step=100
            ),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.20, log=True
            ),
            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg", 1.0, 10.0
            ),
            "random_strength": trial.suggest_float(
                "random_strength", 0.1, 2.0
            ),
            "bagging_temperature": trial.suggest_float(
                "bagging_temperature", 0.0, 5.0
            ),
            "border_count": trial.suggest_int(
                "border_count", 64, 254
            ),
        }

        pipeline = build_catboost_pipeline(
            numerical_features,
            categorical_features,
            params,
        )

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
        )

        trial.set_user_attr(
            "cv_std",
            float(cv_scores.std()),
        )

        return float(cv_scores.mean())

    print(
        f"\nStarting Optuna optimization: "
        f"{N_TRIALS} trials, {N_SPLITS}-fold CV"
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        ),
        study_name="catboost_churn_optimization_cv",
    )

    study.optimize(
        objective,
        n_trials=N_TRIALS,
        n_jobs=1,
        show_progress_bar=True,
    )

    print("\nOPTUNA RESULTS")
    print("--------------")
    print(f"Completed trials: {len(study.trials)}")
    print(f"Best mean CV ROC-AUC: {study.best_value:.4f}")
    print(
        "Best CV standard deviation: "
        f"{study.best_trial.user_attrs['cv_std']:.4f}"
    )
    print("Best parameters:")

    for name, value in study.best_params.items():
        print(f"{name}: {value}")

    # Train the best candidate on the complete training split.
    tuned_pipeline = build_catboost_pipeline(
        numerical_features,
        categorical_features,
        study.best_params,
    )

    tuned_pipeline.fit(X_train, y_train)

    # Evaluate candidate on the original validation split.
    tuned_probabilities = tuned_pipeline.predict_proba(
        X_validation
    )[:, 1]

    tuned_roc_auc = roc_auc_score(
        y_validation,
        tuned_probabilities,
    )

    # Save candidate separately; do not promote automatically.
    candidate_path = MODEL_DIR / "catboost_tuned_cv_candidate.joblib"
    joblib.dump(tuned_pipeline, candidate_path)

    # Save best parameters.
    params_path = MODEL_DIR / "catboost_optuna_cv_best_params.json"

    with open(params_path, "w", encoding="utf-8") as file:
        json.dump(study.best_params, file, indent=4)

    # Export all Optuna trial results.
    trials_df = study.trials_dataframe()

    trials_path = reports_dir / "catboost_optuna_cv_trials.csv"
    trials_df.to_csv(trials_path, index=False)

    # Save cross-validation summary.
    cv_summary = pd.DataFrame([
        {
            "model": "catboost",
            "cv_folds": N_SPLITS,
            "best_mean_cv_roc_auc": study.best_value,
            "best_cv_std": study.best_trial.user_attrs["cv_std"],
            "n_trials": len(study.trials),
        }
    ])

    cv_summary_path = reports_dir / "catboost_cv_summary.csv"
    cv_summary.to_csv(cv_summary_path, index=False)

    # Compare baseline and tuned candidate on validation.
    comparison_df = pd.DataFrame([
        {
            "model": "catboost_baseline",
            "validation_roc_auc": baseline_roc_auc,
        },
        {
            "model": "catboost_optuna_cv_candidate",
            "validation_roc_auc": tuned_roc_auc,
        },
    ])

    comparison_path = reports_dir / "catboost_optuna_cv_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    print("\nBASELINE VS OPTIMIZED CANDIDATE")
    print("--------------------------------")
    print(comparison_df.to_string(index=False))

    print("\nSAVED RESULTS")
    print("-------------")
    print(f"Candidate model: {candidate_path}")
    print(f"Best parameters: {params_path}")
    print(f"Trial history: {trials_path}")
    print(f"CV summary: {cv_summary_path}")
    print(f"Validation comparison: {comparison_path}")

    print("\nOptimization complete.")
    print("The existing best_model.joblib has not been changed.")


if __name__ == "__main__":
    main()
