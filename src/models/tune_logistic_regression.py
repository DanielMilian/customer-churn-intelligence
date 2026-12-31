

import json

import joblib
import optuna
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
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


def build_logistic_pipeline(
    numerical_features,
    categorical_features,
    params,
):
    """Build preprocessing and Logistic Regression pipeline."""

    classifier = LogisticRegression(
        **params,
        solver="saga",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=5000,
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

    # Load existing Logistic Regression baseline.
    baseline_path = MODEL_DIR / "logistic_regression.joblib"

    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Logistic Regression baseline not found: {baseline_path}. "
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

    baseline_pr_auc = average_precision_score(
        y_validation,
        baseline_probabilities,
    )

    print("\nLOGISTIC REGRESSION BASELINE")
    print("----------------------------")
    print(f"Validation ROC-AUC: {baseline_roc_auc:.4f}")
    print(f"Validation PR-AUC:  {baseline_pr_auc:.4f}")

    # Five-fold stratified cross-validation.
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Optuna objective: maximize mean cross-validation ROC-AUC.
    def objective(trial):

        # alpha is the inverse of the old C parameter.
        alpha = trial.suggest_float(
            "alpha",
            0.01,
            1000.0,
            log=True,
        )

        # 0.0 = L2, 1.0 = L1
        l1_ratio = trial.suggest_categorical(
            "l1_ratio",
            [0.0, 1.0],
        )

        params = {
            "alpha": alpha,
            "l1_ratio": l1_ratio,
        }

        pipeline = build_logistic_pipeline(
            numerical_features,
            categorical_features,
            params,
        )

        fold_scores = []

        for train_indices, validation_indices in cv.split(
            X_train,
            y_train,
        ):
            X_fold_train = X_train.iloc[train_indices]
            X_fold_validation = X_train.iloc[validation_indices]

            y_fold_train = y_train.iloc[train_indices]
            y_fold_validation = y_train.iloc[validation_indices]

            pipeline.fit(X_fold_train, y_fold_train)

            probabilities = pipeline.predict_proba(
                X_fold_validation
            )[:, 1]

            fold_score = roc_auc_score(
                y_fold_validation,
                probabilities,
            )

            fold_scores.append(fold_score)

        trial.set_user_attr(
            "cv_std",
            float(pd.Series(fold_scores).std(ddof=0)),
        )

        return float(pd.Series(fold_scores).mean())
    print(
        f"\nStarting Optuna optimization: "
        f"{N_TRIALS} trials, {N_SPLITS}-fold CV"
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        ),
        study_name="logistic_regression_churn_optimization_cv",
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

    # Reconstruct the best parameter configuration.
    best_params = dict(study.best_params)

    # Train the best candidate on the complete training split.
    tuned_pipeline = build_logistic_pipeline(
        numerical_features,
        categorical_features,
        best_params,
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

    tuned_pr_auc = average_precision_score(
        y_validation,
        tuned_probabilities,
    )

    # Save candidate separately; do not promote automatically.
    candidate_path = (
        MODEL_DIR / "logistic_regression_tuned_cv_candidate.joblib"
    )
    joblib.dump(tuned_pipeline, candidate_path)

    # Save best parameters.
    params_path = (
        MODEL_DIR / "logistic_regression_optuna_cv_best_params.json"
    )

    with open(params_path, "w", encoding="utf-8") as file:
        json.dump(best_params, file, indent=4)

    # Export all Optuna trial results.
    trials_df = study.trials_dataframe()

    trials_path = (
        reports_dir / "logistic_regression_optuna_cv_trials.csv"
    )
    trials_df.to_csv(trials_path, index=False)

    # Save cross-validation summary.
    cv_summary = pd.DataFrame([
        {
            "model": "logistic_regression",
            "cv_folds": N_SPLITS,
            "best_mean_cv_roc_auc": study.best_value,
            "best_cv_std": study.best_trial.user_attrs["cv_std"],
            "n_trials": len(study.trials),
        }
    ])

    cv_summary_path = (
        reports_dir / "logistic_regression_cv_summary.csv"
    )
    cv_summary.to_csv(cv_summary_path, index=False)

    # Compare baseline and tuned candidate on validation.
    comparison_df = pd.DataFrame([
        {
            "model": "logistic_regression_baseline",
            "validation_roc_auc": baseline_roc_auc,
            "validation_pr_auc": baseline_pr_auc,
        },
        {
            "model": "logistic_regression_optuna_cv_candidate",
            "validation_roc_auc": tuned_roc_auc,
            "validation_pr_auc": tuned_pr_auc,
        },
    ])

    comparison_path = (
        reports_dir / "logistic_regression_optuna_cv_comparison.csv"
    )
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
