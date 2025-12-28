import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.pkl")


def barakah_score(prob_default):
    """Convert predicted default probability to Barakah Score"""
    return round((1 - prob_default) * 100, 2)

st.set_page_config(
    page_title="BarakaAI",
    page_icon="logo.png",
    layout="centered"
)

st.image("logo.png", width=250)
st.title(" Ethical Credit AI Agent")
st.subheader("Interest-free • Fair • Sustainable Finance")
st.markdown(
    "Evaluate financial responsibility ethically using our AI agent and Barakah Score."
)
st.divider()


col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100, 25)
    gender = st.selectbox("Gender", ["male", "female"])
    education = st.selectbox("Education Level", ["High School", "Bachelor", "Master", "PhD", "Other"])
    income = st.number_input("Annual Income", 0, 1_000_000, 50000)
    emp_exp = st.number_input("Employment Experience (years)", 0, 50, 2)

with col2:
    home_ownership = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
    loan_amount = st.number_input("Requested Financing Amount", 0, 1_000_000, 10000)
    loan_intent = st.selectbox("Financing Purpose", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "OTHER"])
    credit_score = st.number_input("Credit Score", 300, 850, 650)
    cred_hist = st.number_input("Credit History Length (years)", 0, 50, 3)
    prev_default = st.selectbox("Previous Defaults on Record?", ["No", "Yes"])

prev_default = 1 if prev_default == "Yes" else 0

st.divider()

if st.button(" Evaluate Ethical Risk"):
    input_data = pd.DataFrame([{
        "person_age": age,
        "person_gender": gender,
        "person_education": education,
        "person_income": income,
        "person_emp_exp": emp_exp,
        "person_home_ownership": home_ownership,
        "loan_amnt": loan_amount,
        "loan_intent": loan_intent,
        "loan_percent_income": loan_amount / max(income, 1),
        "cb_person_cred_hist_length": cred_hist,
        "credit_score": credit_score,
        "previous_loan_defaults_on_file": prev_default
    }])

    # Predict probability of default
    prob = model.predict_proba(input_data)[0][1]
    score = barakah_score(prob)

    # =========================
    # RESULT DISPLAY
    # =========================
    st.subheader("Ethical Assessment Results")

    if score >= 85:
        st.success(f"Barakah Score: {score}/100\n Strong ethical profile. Financial responsibility appears sustainable.")
    elif score >= 60:
        st.warning(f"Barakah Score: {score}/100\n Moderate risk. Consider reducing amount or improving stability.")
    else:
        st.error(f"Barakah Score: {score}/100\n High risk. This financing may cause financial stress.")

    st.caption("This AI agent avoids interest-based metrics and supports sustainable finance.")
    st.divider()


    with st.expander(" How does the AI agent make decisions?"):
        st.markdown("""
        - Considers income, employment, and credit history.
        - Uses ethical, interest-free risk assessment.
        - Outputs a **Barakah Score** (0–100).
        - Supports sustainable, responsible finance decisions.
        """)
