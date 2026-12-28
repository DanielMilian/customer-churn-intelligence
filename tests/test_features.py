from src.preprocessing.features import (
    split_features_target,
    get_feature_types,
)


def test_split_features_target(sample_customers):
    X, y = split_features_target(sample_customers)

    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert len(X) == len(y)
    assert y.tolist() == [0, 1, 0]


def test_get_feature_types(sample_customers):
    from src.preprocessing.cleaning import clean_data

    cleaned = clean_data(sample_customers)
    X, _ = split_features_target(cleaned)

    numerical, categorical = get_feature_types(X)

    assert "SeniorCitizen" in numerical
    assert "tenure" in numerical
    assert "MonthlyCharges" in numerical
    assert "gender" in categorical
