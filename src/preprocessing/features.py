import pandas as pd


DROP_COLUMNS = ["customerID"]


def split_features_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate input features from the churn target.
    """

    X = df.drop(
        columns=DROP_COLUMNS + ["Churn"]
    )

    y = df["Churn"].map({
        "No": 0,
        "Yes": 1,
    })

    if y.isna().any():
        raise ValueError("Unexpected target values.")

    return X, y


def get_feature_types(
    X: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """
    Identify numerical and categorical features.
    """

    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    return numerical_features, categorical_features
