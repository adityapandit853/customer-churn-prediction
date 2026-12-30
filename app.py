
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

MODEL_DIR = Path("Models")

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    model = joblib.load(MODEL_DIR / "churn_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    features = joblib.load(MODEL_DIR / "features.pkl")
    return model, scaler, features

try:
    model, scaler, features = load_models()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()

# ---------------- HEADER ----------------
st.title("📊 Customer Churn Prediction")
st.caption("Machine Learning Based Customer Retention System")

st.markdown("---")

# ---------------- SIDEBAR ----------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Predict Customer", "Bulk Prediction"]
)

# ---------------- PREDICTION FUNCTION ----------------
def predict_customer(data):

    df = pd.DataFrame([data])

    # Match notebook preprocessing
    df = pd.get_dummies(df, drop_first=True)

    # Match original training feature columns
    df = df.reindex(columns=features, fill_value=0)

    # Apply original scaler
    scaled_data = scaler.transform(df)

    prediction = model.predict(scaled_data)[0]
    probability = model.predict_proba(scaled_data)[0][1]

    return prediction, probability


def recommendation(data, probability):

    if probability >= 0.70:
        return [
            "Offer a personalized retention discount.",
            "Provide priority customer support.",
            "Consider a long-term contract incentive."
        ]

    elif probability >= 0.40:
        return [
            "Contact the customer for feedback.",
            "Offer additional service benefits.",
            "Review monthly billing concerns."
        ]

    return [
        "Maintain regular customer engagement.",
        "Offer loyalty rewards.",
        "Continue monitoring satisfaction."
    ]


# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    st.subheader("Welcome to Customer Churn Analytics")

    st.write(
        "This application predicts whether a telecom customer "
        "is likely to discontinue their subscription."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Algorithms", "3")
    col2.metric("Dataset Customers", "7,043")
    col3.metric("Selected Model", "Logistic Regression")

    st.markdown("---")

    st.subheader("Project Information")

    st.write("""
    **Machine Learning Algorithms**
    - Logistic Regression
    - Random Forest
    - XGBoost

    **Application Capabilities**
    - Individual customer churn prediction
    - Churn probability estimation
    - Risk classification
    - Retention recommendations
    - Bulk customer prediction
    """)

# ---------------- SINGLE PREDICTION ----------------
elif page == "Predict Customer":

    st.subheader("Enter Customer Information")

    with st.form("customer_form"):

        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (Months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])

        with c2:
            multiple = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )
            security = st.selectbox(
                "Online Security",
                ["No", "Yes", "No internet service"]
            )
            backup = st.selectbox(
                "Online Backup",
                ["No", "Yes", "No internet service"]
            )
            protection = st.selectbox(
                "Device Protection",
                ["No", "Yes", "No internet service"]
            )
            support = st.selectbox(
                "Tech Support",
                ["No", "Yes", "No internet service"]
            )

        with c3:
            tv = st.selectbox(
                "Streaming TV",
                ["No", "Yes", "No internet service"]
            )
            movies = st.selectbox(
                "Streaming Movies",
                ["No", "Yes", "No internet service"]
            )
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        monthly = st.number_input(
            "Monthly Charges ($)", 0.0, 500.0, 70.0
        )

        total = st.number_input(
            "Total Charges ($)", 0.0, 100000.0, 840.0
        )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        customer = {
            "Tenure Months": tenure,
            "Monthly Charges": monthly,
            "Total Charges": total,
            "Gender": gender,
            "Senior Citizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "Phone Service": phone,
            "Multiple Lines": multiple,
            "Internet Service": internet,
            "Online Security": security,
            "Online Backup": backup,
            "Device Protection": protection,
            "Tech Support": support,
            "Streaming TV": tv,
            "Streaming Movies": movies,
            "Contract": contract,
            "Paperless Billing": paperless,
            "Payment Method": payment
        }

        try:
            prediction, probability = predict_customer(customer)

            st.markdown("---")
            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                if prediction == 1:
                    st.error("⚠️ Customer Likely to Churn")
                else:
                    st.success("✅ Customer Likely to Stay")

            with col2:
                st.metric(
                    "Churn Probability",
                    f"{probability * 100:.2f}%"
                )

            st.progress(float(probability))

            st.subheader("Risk Classification")

            if probability >= 0.70:
                st.error("HIGH RISK")
            elif probability >= 0.40:
                st.warning("MEDIUM RISK")
            else:
                st.success("LOW RISK")

            st.subheader("Retention Recommendations")

            for item in recommendation(customer, probability):
                st.write("✔️", item)

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ---------------- BULK PREDICTION ----------------
elif page == "Bulk Prediction":

    st.subheader("Bulk Customer Churn Prediction")

    st.write(
        "Upload a CSV containing the 19 customer input features "
        "used during model training."
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded_file:

        try:
            df = pd.read_csv(uploaded_file)

            st.write("Uploaded Data")
            st.dataframe(df.head())

            if st.button("Generate Predictions"):

                encoded = pd.get_dummies(df, drop_first=True)
                encoded = encoded.reindex(
                    columns=features,
                    fill_value=0
                )

                scaled = scaler.transform(encoded)

                predictions = model.predict(scaled)
                probabilities = model.predict_proba(scaled)[:, 1]

                df["Churn Prediction"] = np.where(
                    predictions == 1, "Churn", "No Churn"
                )

                df["Churn Probability"] = (
                    probabilities * 100
                ).round(2)

                df["Risk Level"] = np.select(
                    [
                        probabilities >= 0.70,
                        probabilities >= 0.40
                    ],
                    ["High", "Medium"],
                    default="Low"
                )

                st.success("Predictions generated successfully!")
                st.dataframe(df)

                st.download_button(
                    "Download Predictions CSV",
                    df.to_csv(index=False),
                    "customer_churn_predictions.csv",
                    "text/csv"
                )

        except Exception as e:
            st.error(f"Error processing CSV: {e}")
