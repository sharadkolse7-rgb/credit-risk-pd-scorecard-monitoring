"""Streamlit dashboard for Streamlit Community Cloud / Hugging Face Spaces."""
import sys
from pathlib import Path
import pandas as pd
import streamlit as st
sys.path.insert(0,str(Path(__file__).parent/"src"))
from pd_scorecard.scoring import score_applicant
st.set_page_config(page_title="PD Scorecard Monitoring",layout="wide")
st.title("Credit Risk PD Scorecard + Monitoring")
st.caption("Synthetic data only. No real customer, bureau, AECB or SIMAH data. Portfolio demonstration, not a lending decision system.")
root=Path(__file__).parent
metrics=root/"results"/"model_metrics.csv"
if metrics.exists():
    st.subheader("Champion vs challenger")
    st.dataframe(pd.read_csv(metrics),use_container_width=True)
for title,file in [("Cutoff policy (OOT)","cutoff_policy_oot.csv"),("Decile bad capture (OOT)","decile_bad_capture_oot.csv"),("Feature PSI","feature_psi_train_vs_oot.csv"),("Fairness by segment","fairness_by_segment_oot.csv")]:
    p=root/"results"/file
    if p.exists():
        st.subheader(title); st.dataframe(pd.read_csv(p),use_container_width=True)
st.subheader("Score an applicant")
with st.form("score"):
    segment=st.selectbox("Segment",["salaried_prime","salaried_mass","self_employed","thin_file"])
    monthly_income=st.number_input("Monthly income",1000,60000,8500)
    employment_tenure_months=st.number_input("Employment tenure (months)",0,240,42)
    bureau_tenure_months=st.number_input("Bureau tenure (months)",0,300,72)
    utilisation=st.slider("Utilisation",0.0,1.15,0.42)
    enquiries_6m=st.number_input("Enquiries (6m)",0,12,2)
    dpd_30_12m=st.number_input("30+ DPD count (12m)",0,8,0)
    dpd_90_24m=st.number_input("90+ DPD count (24m)",0,5,0)
    loan_amount=st.number_input("Loan amount",5000,350000,60000)
    loan_tenure_months=st.selectbox("Loan tenure",[12,24,36,48,60],index=2)
    debt_burden_ratio=st.slider("Debt burden ratio",0.0,1.2,0.38)
    income_stability=st.slider("Income stability",0.0,1.0,0.82)
    submitted=st.form_submit_button("Score")
if submitted:
    result=score_applicant(locals().copy() if False else {"segment":segment,"monthly_income":monthly_income,"employment_tenure_months":employment_tenure_months,"bureau_tenure_months":bureau_tenure_months,"utilisation":utilisation,"enquiries_6m":int(enquiries_6m),"dpd_30_12m":int(dpd_30_12m),"dpd_90_24m":int(dpd_90_24m),"loan_amount":loan_amount,"loan_tenure_months":int(loan_tenure_months),"debt_burden_ratio":debt_burden_ratio,"income_stability":income_stability})
    st.metric("PD",f"{result['pd']:.2%}"); st.metric("Score",result["score"]); st.write("Decision band:",result["decision"]); st.json(result["reason_codes"])
