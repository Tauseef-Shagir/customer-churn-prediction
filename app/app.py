import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")

THRESHOLD = 0.4  # decision threshold chosen with the cost analysis


@st.cache_resource
def load_files():
    model = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    columns = joblib.load("columns.joblib")
    return model, scaler, columns


model, scaler, columns = load_files()

st.title("Customer Churn Predictor")
st.write(
    "Enter a telecom customer's details to estimate the chance that they will leave. "
    "This is a demo model trained on a public dataset, so the result is an estimate, "
    "not a fact about a real customer."
)

# ---------- main inputs ----------
col1, col2 = st.columns(2)
with col1:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="contract")
    tenure = st.slider("Tenure (months)", 0, 72, 12, key="tenure")
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"], key="internet")
with col2:
    monthly = st.slider("Monthly charges", 18.0, 120.0, 70.0, step=0.5, key="monthly")
    payment = st.selectbox(
        "Payment method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        key="payment",
    )
    paperless = st.selectbox("Paperless billing", ["Yes", "No"], key="paperless")

# ---------- extra details ----------
with st.expander("More customer details"):
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"], key="gender")
        senior = st.selectbox("Senior citizen", ["No", "Yes"], key="senior")
        partner = st.selectbox("Has a partner", ["No", "Yes"], key="partner")
        dependents = st.selectbox("Has dependents", ["No", "Yes"], key="dependents")
        phone = st.selectbox("Phone service", ["Yes", "No"], key="phone")
        if phone == "No":
            multiple = st.selectbox("Multiple lines", ["No phone service"], key="multiple")
        else:
            multiple = st.selectbox("Multiple lines", ["No", "Yes"], key="multiple")
    with c2:
        addon_options = ["No internet service"] if internet == "No" else ["No", "Yes"]
        online_security = st.selectbox("Online security", addon_options, key="online_security")
        online_backup = st.selectbox("Online backup", addon_options, key="online_backup")
        device_protection = st.selectbox("Device protection", addon_options, key="device_protection")
        tech_support = st.selectbox("Tech support", addon_options, key="tech_support")
        streaming_tv = st.selectbox("Streaming TV", addon_options, key="streaming_tv")
        streaming_movies = st.selectbox("Streaming movies", addon_options, key="streaming_movies")


def predict_churn_probability(row):
    """Turn one customer's raw details into model input and return P(churn)."""
    df_row = pd.DataFrame([row])
    encoded = pd.get_dummies(df_row)
    # Keep exactly the columns the model was trained on, in the same order.
    # Columns that are missing (including the ones dropped by drop_first) become 0.
    encoded = encoded.reindex(columns=columns, fill_value=0).astype(float)
    scaled = scaler.transform(encoded)  # transform only: never fit on new data
    return float(model.predict_proba(scaled)[0, 1])


if st.button("Predict churn risk", type="primary"):
    row = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": tenure * monthly,  # estimated as tenure x monthly charges
    }
    prob = predict_churn_probability(row)

    st.subheader("Result")
    st.metric("Estimated chance of leaving", f"{prob:.0%}")
    st.progress(min(max(prob, 0.0), 1.0))

    if prob >= THRESHOLD:
        st.error(
            f"High risk: the probability is at or above the {THRESHOLD:.1f} threshold, "
            "so this customer would be flagged for a retention offer."
        )
    else:
        st.success(
            f"Lower risk: the probability is below the {THRESHOLD:.1f} threshold, "
            "so this customer would not be flagged."
        )
    st.caption("Total charges are estimated as tenure x monthly charges.")
