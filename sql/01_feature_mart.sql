-- DuckDB-compatible feature mart example.
-- Input table: applications (synthetic in this repo, replace with governed warehouse tables in production).
CREATE OR REPLACE VIEW feature_mart_applications AS
SELECT
    application_id,
    CAST(application_month AS VARCHAR) AS application_month,
    segment,
    monthly_income,
    employment_tenure_months,
    bureau_tenure_months,
    utilisation,
    enquiries_6m,
    dpd_30_12m,
    dpd_90_24m,
    loan_amount,
    loan_tenure_months,
    debt_burden_ratio,
    income_stability,
    CASE WHEN utilisation > 0.80 THEN 1 ELSE 0 END AS high_utilisation_flag,
    CASE WHEN enquiries_6m >= 4 THEN 1 ELSE 0 END AS enquiry_burst_flag,
    CASE WHEN bureau_tenure_months < 12 THEN 1 ELSE 0 END AS thin_file_flag,
    approved,
    default_12m
FROM applications;
