import pandas as pd


REQUIRED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def validate_data(df: pd.DataFrame) -> dict:
    """
    Check the structure and quality of the customer dataset.
    """

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    report = {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(
            df["customerID"].duplicated().sum()
        ),
        "missing_values": df.isna().sum(),
        "churn_values": df["Churn"].value_counts(dropna=False),
        "invalid_churn_values": (
            df.loc[
                ~df["Churn"].isin(["Yes", "No"]),
                "Churn",
            ].unique().tolist()
        ),
    }

    return report
