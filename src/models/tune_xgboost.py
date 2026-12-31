

import json

import joblib
import optuna
import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)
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


def build_xgboost_pipeline(
    numerical_features,
    categorical_features,
    params,
    y_train,
):
    """Build preprocessing and XGBoost classification pipeline."""

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    scale_pos_weight = negative_count / positive_count

    classifier = XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=1,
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

    # Load existing XGBoost baseline.
    baseline_path = MODEL_DIR / "xgboost.joblib"

    if not baseline_path.exists():
        raise FileNotFoundError(
            f"XGBoost baseline not found: {baseline_path}. "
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

    print("\nXGBOOST BASELINE")
    print("----------------")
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

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 300, 900, step=100
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 7
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.20, log=True
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "min_child_weight": trial.suggest_int(
                "min_child_weight", 1, 10
            ),
            "gamma": trial.suggest_float(
                "gamma", 0.0, 5.0
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 0.1, 10.0, log=True
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 0.0, 5.0
            ),
        }

        fold_scores = []

        for train_indices, validation_indices in cv.split(
            X_train,
            y_train,
        ):
            X_fold_train = X_train.iloc[train_indices]
            X_fold_validation = X_train.iloc[validation_indices]

            y_fold_train = y_train.iloc[train_indices]
            y_fold_validation = y_train.iloc[validation_indices]

            pipeline = build_xgboost_pipeline(
                numerical_features,
                categorical_features,
                params,
                y_fold_train,
            )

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
        study_name="xgboost_churn_optimization_cv",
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
    tuned_pipeline = build_xgboost_pipeline(
        numerical_features,
        categorical_features,
        study.best_params,
        y_train,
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
    candidate_path = MODEL_DIR / "xgboost_tuned_cv_candidate.joblib"
    joblib.dump(tuned_pipeline, candidate_path)

    # Save best parameters.
    params_path = MODEL_DIR / "xgboost_optuna_cv_best_params.json"

    with open(params_path, "w", encoding="utf-8") as file:
        json.dump(study.best_params, file, indent=4)

    # Export all Optuna trial results.
    trials_df = study.trials_dataframe()

    trials_path = reports_dir / "xgboost_optuna_cv_trials.csv"
    trials_df.to_csv(trials_path, index=False)

    # Save cross-validation summary.
    cv_summary = pd.DataFrame([
        {
            "model": "xgboost",
            "cv_folds": N_SPLITS,
            "best_mean_cv_roc_auc": study.best_value,
            "best_cv_std": study.best_trial.user_attrs["cv_std"],
            "n_trials": len(study.trials),
        }
    ])

    cv_summary_path = reports_dir / "xgboost_cv_summary.csv"
    cv_summary.to_csv(cv_summary_path, index=False)

    # Compare baseline and tuned candidate on validation.
    comparison_df = pd.DataFrame([
        {
            "model": "xgboost_baseline",
            "validation_roc_auc": baseline_roc_auc,
            "validation_pr_auc": baseline_pr_auc,
        },
        {
            "model": "xgboost_optuna_cv_candidate",
            "validation_roc_auc": tuned_roc_auc,
            "validation_pr_auc": tuned_pr_auc,
        },
    ])

    comparison_path = (
        reports_dir / "xgboost_optuna_cv_comparison.csv"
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
