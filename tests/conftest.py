import pandas as pd
import pytest


@pytest.fixture
def sample_customers():
    return pd.DataFrame({
        "customerID": ["C001", "C002", "C003"],
        "gender": ["Male", "Female", "Male"],
        "SeniorCitizen": [0, 0, 1],
        "Partner": ["Yes", "No", "Yes"],
        "Dependents": ["No", "No", "Yes"],
        "tenure": ["12", "0", "24"],
        "PhoneService": ["Yes", "No", "Yes"],
        "MultipleLines": ["No", "No phone service", "Yes"],
        "InternetService": ["DSL", "DSL", "Fiber optic"],
        "OnlineSecurity": ["Yes", "No", "No"],
        "OnlineBackup": ["No", "No", "Yes"],
        "DeviceProtection": ["Yes", "No", "No"],
        "TechSupport": ["No", "No", "Yes"],
        "StreamingTV": ["No", "No", "Yes"],
        "StreamingMovies": ["Yes", "No", "Yes"],
        "Contract": ["One year", "Month-to-month", "Two year"],
        "PaperlessBilling": ["Yes", "No", "Yes"],
        "PaymentMethod": [
            "Mailed check",
            "Electronic check",
            "Credit card (automatic)",
        ],
        "MonthlyCharges": ["65.5", "20.0", "95.0"],
        "TotalCharges": ["786.0", " ", "2280.0"],
        "Churn": ["No", "Yes", "No"],
    })
