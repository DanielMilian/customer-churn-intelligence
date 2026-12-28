import pandas as pd
import pytest

from src.preprocessing.cleaning import clean_data


def test_clean_data_converts_numeric_columns(sample_customers):
    cleaned = clean_data(sample_customers)

    assert pd.api.types.is_numeric_dtype(cleaned["tenure"])
    assert pd.api.types.is_numeric_dtype(cleaned["MonthlyCharges"])
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])


def test_clean_data_fills_zero_tenure_total_charges(sample_customers):
    cleaned = clean_data(sample_customers)

    assert cleaned.loc[1, "TotalCharges"] == 0


def test_clean_data_removes_whitespace(sample_customers):
    sample_customers.columns = [
    f" {column} " for column in sample_customers.columns
    ]

    gender_column = next(
        column for column in sample_customers.columns
        if column.strip() == "gender"
    )

    sample_customers[gender_column] = [
        " Male ", " Female ", " Male "
    ]
    cleaned = clean_data(sample_customers)

    assert "customerID" in cleaned.columns
    assert cleaned.loc[0, "gender"] == "Male"


def test_clean_data_rejects_missing_total_charges(sample_customers):
    sample_customers.loc[0, "TotalCharges"] = " "

    with pytest.raises(ValueError, match="TotalCharges contains missing"):
        clean_data(sample_customers)


def test_clean_data_rejects_duplicate_customer_ids(sample_customers):
    sample_customers.loc[1, "customerID"] = "C001"

    with pytest.raises(ValueError, match="Duplicate customer IDs"):
        clean_data(sample_customers)


def test_clean_data_rejects_invalid_churn_values(sample_customers):
    sample_customers.loc[0, "Churn"] = "Maybe"

    with pytest.raises(ValueError, match="Unexpected values found in Churn"):
        clean_data(sample_customers)
