import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Telco customer churn dataset.
    """

    df = df.copy()

    # Remove accidental whitespace from column names and text values.
    df.columns = df.columns.str.strip()

    categorical_columns = df.select_dtypes(
        include=["object", "str"]
    ).columns
    
    for column in categorical_columns:
        df[column] = df[column].str.strip()

    # Convert numeric columns to their correct types.
    df["tenure"] = pd.to_numeric(
        df["tenure"], errors="raise"
    )

    df["MonthlyCharges"] = pd.to_numeric(
        df["MonthlyCharges"], errors="raise"
    )

    # Blank TotalCharges values are represented as NaN.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # In this dataset, customers with zero tenure have no
    # accumulated charges. Their blank TotalCharges is zero.
    zero_tenure = df["tenure"] == 0
    df.loc[zero_tenure, "TotalCharges"] = (
        df.loc[zero_tenure, "TotalCharges"].fillna(0)
    )

    # Do not silently fill unexpected missing charge values.
    if df["TotalCharges"].isna().any():
        raise ValueError(
            "TotalCharges contains missing values for "
            "customers with non-zero tenure."
        )

    # Basic integrity checks.
    if df["customerID"].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")

    if not df["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Unexpected values found in Churn.")

    return df
