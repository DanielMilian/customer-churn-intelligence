import pytest

from src.data.validation import validate_data


def test_validate_data_returns_report(sample_customers):
    report = validate_data(sample_customers)

    assert report["rows"] == 3
    assert report["columns"] == 21
    assert report["duplicate_rows"] == 0
    assert report["duplicate_customer_ids"] == 0
    assert report["invalid_churn_values"] == []


def test_validate_data_detects_duplicate_customer_ids(sample_customers):
    sample_customers.loc[1, "customerID"] = "C001"

    report = validate_data(sample_customers)

    assert report["duplicate_customer_ids"] == 1


def test_validate_data_rejects_missing_columns(sample_customers):
    sample_customers = sample_customers.drop(columns=["Contract"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(sample_customers)
