"""Synthetic credit application generator.

All records are simulated. No real customer, bureau, AECB or SIMAH data is used.
Default risk is driven by economically sensible variables so model behaviour can
be explained and challenged in an interview.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

SEGMENTS = ["salaried_prime", "salaried_mass", "self_employed", "thin_file"]

def generate_applications(n: int = 60000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.period_range("2023-01", "2025-06", freq="M")
    month_idx = rng.integers(0, len(months), n)
    application_month = months[month_idx].astype(str)
    segment = rng.choice(SEGMENTS, n, p=[0.34, 0.34, 0.20, 0.12])
    seg_income = np.select([segment=="salaried_prime", segment=="salaried_mass", segment=="self_employed"], [14500, 7500, 9800], 5200)
    monthly_income = np.clip(rng.lognormal(np.log(seg_income), 0.42), 1800, 60000)
    employment_tenure_months = np.clip(rng.gamma(2.2, 22, n) + (segment=="salaried_prime")*18, 1, 240)
    bureau_tenure_months = np.clip(rng.gamma(2.5, 28, n) - (segment=="thin_file")*35, 0, 300)
    utilisation = np.clip(rng.beta(2.0, 3.2, n) + (segment=="thin_file")*0.08, 0, 1.15)
    enquiries_6m = np.clip(rng.poisson(1.1 + utilisation*1.4, n), 0, 12)
    dpd_30_12m = np.clip(rng.poisson(0.25 + utilisation*0.9, n), 0, 8)
    dpd_90_24m = np.clip(rng.poisson(0.06 + dpd_30_12m*0.16, n), 0, 5)
    existing_obligations = np.clip(monthly_income * rng.beta(2, 5, n) * (0.7 + utilisation), 0, monthly_income*0.95)
    loan_amount = np.clip(monthly_income * rng.uniform(2, 18, n), 5000, 350000)
    loan_tenure_months = rng.choice([12,24,36,48,60], n, p=[.12,.25,.34,.19,.10])
    # approximate EMI at 11% annual
    r=0.11/12
    emi = loan_amount*r/(1-(1+r)**(-loan_tenure_months))
    debt_burden_ratio = np.clip((existing_obligations+emi)/monthly_income, 0, 1.4)
    income_stability = np.clip(rng.beta(5,2,n) - (segment=="self_employed")*0.18, 0, 1)
    # mild macro drift in later months to make OOT monitoring meaningful
    macro_stress = np.clip((month_idx-18)/18, 0, 1)*0.22
    logit = (-3.15 + 2.75*utilisation + 0.45*enquiries_6m + 0.70*dpd_30_12m + 1.05*dpd_90_24m
             + 2.0*debt_burden_ratio - 0.012*np.log1p(monthly_income)*8 - 0.010*employment_tenure_months
             - 0.006*bureau_tenure_months - 0.75*income_stability + macro_stress
             + np.select([segment=="self_employed", segment=="thin_file"], [0.22,0.34], 0))
    true_pd = 1/(1+np.exp(-logit))
    default_12m_true = (rng.random(n) < true_pd).astype(int)
    # Legacy policy: imperfect score, hard rules, manual-review noise.
    legacy_score = 720 - 155*utilisation - 18*enquiries_6m - 34*dpd_30_12m - 58*dpd_90_24m - 95*debt_burden_ratio + 0.18*employment_tenure_months + rng.normal(0,28,n)
    approved = ((legacy_score >= 565) & (dpd_90_24m <= 2) & (debt_burden_ratio <= 0.85)).astype(int)
    df = pd.DataFrame({
        "application_id": [f"APP{i:07d}" for i in range(n)],
        "application_month": application_month,
        "segment": segment,
        "monthly_income": monthly_income.round(2),
        "employment_tenure_months": employment_tenure_months.round(1),
        "bureau_tenure_months": bureau_tenure_months.round(1),
        "utilisation": utilisation.round(4),
        "enquiries_6m": enquiries_6m.astype(int),
        "dpd_30_12m": dpd_30_12m.astype(int),
        "dpd_90_24m": dpd_90_24m.astype(int),
        "existing_obligations": existing_obligations.round(2),
        "loan_amount": loan_amount.round(2),
        "loan_tenure_months": loan_tenure_months.astype(int),
        "emi": emi.round(2),
        "debt_burden_ratio": debt_burden_ratio.round(4),
        "income_stability": income_stability.round(4),
        "legacy_score": legacy_score.round(1),
        "approved": approved,
        "true_pd": true_pd.round(5),
        "default_12m_true": default_12m_true,
    })
    # Outcome is only observed for approved/booked applicants.
    df["default_12m"] = np.where(df.approved==1, df.default_12m_true, np.nan)
    # Synthetic DPD buckets for roll-rate monitoring, booked accounts only.
    u=rng.random(n)
    df["dpd_bucket_6m"] = np.select([(df.approved==0),(df.default_12m_true==1)&(u<0.55),(df.default_12m_true==1)], ["not_booked","90+","31-90"], np.select([u<0.82,u<0.94],["current","1-30"],"31-90"))
    u2=rng.random(n)
    df["dpd_bucket_12m"] = np.select([(df.approved==0),(df.default_12m_true==1)&(u2<0.72),(df.default_12m_true==1)], ["not_booked","90+","31-90"], np.select([u2<0.86,u2<0.96],["current","1-30"],"31-90"))
    return df.sort_values(["application_month","application_id"]).reset_index(drop=True)

def split_by_time(df: pd.DataFrame):
    train = df[df.application_month <= "2024-06"].copy()
    test = df[(df.application_month >= "2024-07") & (df.application_month <= "2024-12")].copy()
    oot = df[df.application_month >= "2025-01"].copy()
    return train, test, oot
