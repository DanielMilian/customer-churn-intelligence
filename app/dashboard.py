
import json

import joblib
import pandas as pd
import streamlit as st

from src.config import MODEL_DIR, PROCESSED_DATA_DIR, ROOT_DIR
from src.models.predict import predict_churn


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
)

FIGURES_DIR = ROOT_DIR / "reports" / "figures"


# --------------------------------------------------
# DATA AND MODEL LOADING
# --------------------------------------------------

@st.cache_data
def load_data():
    data_path = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {data_path}"
        )

    return pd.read_csv(data_path)


@st.cache_data
def load_threshold():
    threshold_path = MODEL_DIR / "best_threshold.json"

    if not threshold_path.exists():
        raise FileNotFoundError(
            f"Threshold configuration not found: {threshold_path}"
        )

    with open(threshold_path, encoding="utf-8") as file:
        return json.load(file)["threshold"]


@st.cache_resource
def load_model():
    model_path = MODEL_DIR / "best_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    return joblib.load(model_path)


def get_model_name(model):
    """Identify the classifier inside the saved sklearn pipeline."""
    classifier = model.named_steps["classifier"]

    return classifier.__class__.__name__.replace("Classifier", "")


def show_figure(filename, caption):
    """Display a saved project visualization."""
    image_path = FIGURES_DIR / filename

    if image_path.exists():
        st.image(str(image_path), caption=caption, width="stretch")
    else:
        st.warning(f"Visualization not found: {filename}")


# --------------------------------------------------
# LOAD APPLICATION DATA
# --------------------------------------------------

st.title("📊 Customer Churn Intelligence")

st.markdown(
    """
    Explore customer churn patterns, understand model performance,
    and estimate churn risk for individual customers.

    **Dataset:** IBM Telco Customer Churn
    """
)

try:
    df = load_data()
    threshold = load_threshold()
    model = load_model()
    model_name = get_model_name(model)

except (FileNotFoundError, ValueError, KeyError, AttributeError) as error:
    st.error(str(error))
    st.stop()


# --------------------------------------------------
# SELECTED MODEL INFORMATION
# --------------------------------------------------

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Selected ML Model",
        model_name,
    )

with col2:
    st.metric(
        "Classification Threshold",
        f"{threshold:.2f}",
    )

st.divider()


# --------------------------------------------------
# BUSINESS OVERVIEW METRICS
# --------------------------------------------------

total_customers = len(df)
churned_customers = (df["Churn"] == "Yes").sum()
churn_rate = churned_customers / total_customers * 100
average_monthly_charges = df["MonthlyCharges"].mean()

st.subheader("Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Churned Customers", f"{churned_customers:,}")
col3.metric("Churn Rate", f"{churn_rate:.1f}%")
col4.metric("Average Monthly Charges", f"${average_monthly_charges:.2f}")

st.divider()


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------

overview_tab, analytics_tab, performance_tab, prediction_tab = st.tabs(
    [
        "Overview",
        "Customer Analytics",
        "Model Performance",
        "Predict Churn",
    ]
)


# --------------------------------------------------
# TAB 1: OVERVIEW
# --------------------------------------------------

with overview_tab:

    st.subheader("Customer Churn Distribution")

    churn_counts = (
        df["Churn"]
        .value_counts()
        .reindex(["No", "Yes"], fill_value=0)
    )

    col1, col2 = st.columns(2)

    with col1:
        st.bar_chart(
            churn_counts,
            x_label="Churn Status",
            y_label="Number of Customers",
        )

    with col2:
        show_figure(
            "churn_distribution.png",
            "Customer churn distribution",
        )

    st.subheader("Key Observations")

    st.markdown(
        f"""
        - The dataset contains **{total_customers:,} customers**.
        - **{churn_rate:.1f}%** of customers have churned.
        - Average monthly charges are **${average_monthly_charges:.2f}**.
        - The selected classification threshold is **{threshold:.2f}**.
        """
    )


# --------------------------------------------------
# TAB 2: CUSTOMER ANALYTICS
# --------------------------------------------------

with analytics_tab:

    st.subheader("Churn by Contract Type")

    contract_churn = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index",
    ) * 100

    if "Yes" in contract_churn.columns:
        contract_churn = contract_churn[["Yes"]].rename(
            columns={"Yes": "Churn Rate (%)"}
        )

        st.bar_chart(
            contract_churn,
            y_label="Churn Rate (%)",
        )

    st.caption(
        "Percentage of customers who churned within each contract group."
    )

    col1, col2 = st.columns(2)

    with col1:
        show_figure(
            "churn_by_contract.png",
            "Churn distribution by contract",
        )

    with col2:
        show_figure(
            "tenure_by_churn.png",
            "Customer tenure by churn status",
        )

    st.subheader("Churn by Internet Service")

    internet_churn = pd.crosstab(
        df["InternetService"],
        df["Churn"],
        normalize="index",
    ) * 100

    if "Yes" in internet_churn.columns:
        internet_churn = internet_churn[["Yes"]].rename(
            columns={"Yes": "Churn Rate (%)"}
        )

        st.bar_chart(
            internet_churn,
            y_label="Churn Rate (%)",
        )


# --------------------------------------------------
# TAB 3: MODEL PERFORMANCE
# --------------------------------------------------

with performance_tab:

    st.subheader("Model Evaluation")

    st.markdown(
        f"""
        **Selected model:** {model_name}

        **Evaluation:** Held-out test set

        **Classification threshold:** `{threshold:.2f}`

        A customer is classified as likely to churn when the predicted
        churn probability is greater than or equal to this threshold.
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        show_figure(
            "confusion_matrix.png",
            "Confusion Matrix",
        )

    with col2:
        show_figure(
            "roc_curve.png",
            "ROC Curve",
        )

    st.subheader("Feature Explainability")

    col1, col2 = st.columns(2)

    with col1:
        show_figure(
            "shap_bar.png",
            "SHAP Feature Importance",
        )

    with col2:
        show_figure(
            "shap_summary.png",
            "SHAP Summary Plot",
        )

    st.caption(
        "SHAP explanations describe model contributions, not causal effects."
    )


# --------------------------------------------------
# TAB 4: INDIVIDUAL CUSTOMER PREDICTION
# --------------------------------------------------

with prediction_tab:

    st.subheader("Predict Customer Churn")

    st.markdown(
        """
        Enter customer characteristics to estimate their churn risk.
        The model will use the saved validation-selected threshold.
        """
    )

    with st.form("customer_prediction_form"):

        st.markdown("#### Customer Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No",
            )

            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])

        with col2:
            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=72,
                value=12,
            )

            phone_service = st.selectbox("Phone Service", ["Yes", "No"])

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"],
            )

        with col3:
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=1.0,
            )

            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=840.0,
                step=10.0,
            )

        st.markdown("#### Services and Contract")

        col1, col2, col3 = st.columns(3)

        with col1:
            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"],
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"],
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"],
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"],
            )

        with col2:
            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"],
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"],
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"],
            )

        with col3:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"],
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"],
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        submitted = st.form_submit_button(
            "Predict Churn Risk",
            type="primary",
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }])

        try:
            result = predict_churn(customer)

            probability = result["churn_probability"].iloc[0]
            prediction = result["predicted_churn"].iloc[0]

            st.divider()
            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Churn Probability",
                    f"{probability:.1%}",
                )

                st.progress(float(probability))

            with col2:
                if prediction:
                    st.error("High churn risk — model predicts churn.")
                else:
                    st.success("Lower churn risk — model predicts no churn.")

                st.metric(
                    "Classification Threshold",
                    f"{threshold:.2f}",
                )

            st.caption(
                "This is a model estimate, not a certainty about customer behavior."
            )

        except (ValueError, FileNotFoundError) as error:
            st.error(str(error))


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Customer Churn Intelligence | IBM Telco Customer Churn Dataset "
    "| Machine Learning Portfolio Project"
)
