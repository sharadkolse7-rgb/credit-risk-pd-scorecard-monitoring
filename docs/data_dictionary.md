# Data dictionary and assumptions

This document describes every column produced by
`src/pd_scorecard/data_generation.py`, what role each column is allowed to
play, and the assumptions a reviewer should challenge. It is kept honest by
`tests/test_data_dictionary.py`, which fails if the generator produces a
column that is not documented here, or if a leakage column is ever added to
the model feature list.

> **Data honesty:** every record is synthetic, generated in this repo with a
> fixed seed. No real customer, bureau, AECB, SIMAH or employer data is used.
> Amounts are in unspecified currency units; they are not claimed to be AED,
> SAR or INR amounts from any real portfolio.

## Column roles

Each column has exactly one role:

- **Model input** - may be used by the champion/challenger at application time.
- **Intermediate** - used to derive another field; excluded from the model to
  avoid feeding the same information twice.
- **Policy / selection** - describes the legacy approval decision. Never a
  model input, because training on it would teach the model the old policy.
- **Label** - the observed outcome used for training and evaluation.
- **Simulation truth (leakage)** - the invented ground truth behind the
  synthetic data. Exists only so the simulation can be audited. Using it as
  a feature would be target leakage and would invalidate every metric.
- **Monitoring only** - post-origination information, available only after
  booking. Never available at application time.
- **Key / split** - identifiers and time keys for splitting and monitoring.

## Columns

| Column | Type | Role | Definition and generation | Range / values |
|---|---|---|---|---|
| `application_id` | string | Key / split | Sequential synthetic identifier, `APP` plus zero-padded row number. Not a real account or customer ID. | `APP0000000` upwards |
| `application_month` | string (`YYYY-MM`) | Key / split | Application month, drawn uniformly over Jan 2023-Jun 2025. Drives the time-based train/test/out-of-time split; never a model input, so the model cannot memorise calendar time. | `2023-01` to `2025-06` |
| `segment` | string | Model input | Synthetic applicant segment, drawn with probabilities 34/34/20/12%. Segment shifts income, tenure, utilisation and the true default logit. It is a modelling segment, not a protected characteristic, and the fairness table by segment is not a legal fairness assessment. | `salaried_prime`, `salaried_mass`, `self_employed`, `thin_file` |
| `monthly_income` | float | Model input | Gross monthly income in unspecified currency units. Lognormal around a segment-specific centre (14,500 / 7,500 / 9,800 / 5,200), clipped. Self-declared vs verified income is not distinguished, which a real lender would need to fix. | 1,800 to 60,000 |
| `employment_tenure_months` | float | Model input | Months in current employment. Gamma-distributed, with salaried-prime applicants shifted up by 18 months. | 1 to 240 |
| `bureau_tenure_months` | float | Model input | Months since first bureau record. Gamma-distributed, with thin-file applicants shifted down by 35 months. A proxy for credit-history depth, not a bureau score. | 0 to 300 |
| `utilisation` | float | Model input | Revolving credit utilisation ratio (balance / limit). Beta-distributed, thin-file shifted up. Values above 1.0 represent over-limit balances, which is why the clip is 1.15 and the API accepts up to 1.5. | 0 to 1.15 |
| `enquiries_6m` | int | Model input | Credit enquiries in the last 6 months. Poisson with mean rising in utilisation, so enquiry behaviour is correlated with utilisation by construction. | 0 to 12 |
| `dpd_30_12m` | int | Model input | Count of 30+ days-past-due events in the last 12 months. Poisson with mean rising in utilisation. | 0 to 8 |
| `dpd_90_24m` | int | Model input | Count of 90+ DPD events in the last 24 months. Poisson with mean rising in `dpd_30_12m`, so severe delinquency is nested inside milder delinquency. Also a legacy-policy hard rule (see `approved`). | 0 to 5 |
| `existing_obligations` | float | Intermediate | Existing monthly debt obligations. Modelled as a fraction of income that rises with utilisation, capped at 95% of income. Excluded from the model because it enters `debt_burden_ratio`; using both would double-count affordability. | 0 to 95% of `monthly_income` |
| `loan_amount` | float | Model input | Requested loan amount, drawn as 2-18x monthly income and clipped. Note this makes loan amount partly a proxy for income; a real application file would also carry product, purpose and collateral, none of which are simulated. | 5,000 to 350,000 |
| `loan_tenure_months` | int | Model input | Requested tenure, drawn from a fixed menu. | 12, 24, 36, 48, 60 |
| `emi` | float | Intermediate | Equated monthly instalment on the requested loan at a fixed 11% annual rate for every applicant. Excluded from the model because it enters `debt_burden_ratio`. The single fixed rate means pricing/risk-based rate variation is not simulated. | Derived, positive |
| `debt_burden_ratio` | float | Model input | Affordability ratio: (`existing_obligations` + `emi`) / `monthly_income`. Clipped at 1.4, so values above 1 mean obligations exceed income. Also a legacy-policy hard rule (see `approved`). | 0 to 1.4 |
| `income_stability` | float | Model input | Synthetic 0-1 stability score for income regularity, beta-distributed with self-employed applicants shifted down. In a real lender this would need an auditable definition (for example salary-credit regularity); here it is an invented construct and should be challenged as such. | 0 to 1 |
| `legacy_score` | float | Policy / selection | The old policy's imperfect score: a linear function of utilisation, enquiries, DPD history, debt burden and employment tenure, plus Gaussian noise (sd 28). The noise is deliberate - it is why the legacy policy approves some risky and declines some safe applicants, which is what makes reject inference non-trivial. Never a model input. | Unbounded in principle; about 110 to 765 in the default 60,000-row run |
| `approved` | int (0/1) | Policy / selection | Legacy approval decision: `legacy_score >= 565` and `dpd_90_24m <= 2` and `debt_burden_ratio <= 0.85`. Approval and booking are collapsed into one step; take-up, disbursement failure and first-payment default are not simulated. About 37% of applicants are approved. | 0 or 1 |
| `true_pd` | float | Simulation truth (leakage) | The invented probability of default used to draw the outcome. A logistic function of utilisation, enquiries, DPD history, debt burden, income, tenures, income stability, segment and a macro-stress term (below). This is the single most important leakage column: it is the answer key, and no model, feature or monitoring table may use it. | 0 to 1 |
| `default_12m_true` | int (0/1) | Simulation truth (leakage) | Bernoulli draw from `true_pd` for every applicant, including rejected ones. In reality this is unobservable for rejects; it exists here only to audit the simulation. Training or evaluating on it for rejected applicants would overstate what any real lender could know. | 0 or 1 |
| `default_12m` | float (0/1 or NaN) | Label | The observed 12-month default label: equal to `default_12m_true` for approved applicants, `NaN` for rejected applicants. This missingness is the selection-bias problem the reject-inference step addresses. Note there is no explicit default definition (for example 90+ DPD, write-off, restructuring); the label is a probability draw, which a real portfolio would need to replace with a governed definition. | 0, 1, or `NaN` if rejected |
| `dpd_bucket_6m` | string | Monitoring only | Synthetic DPD bucket 6 months after booking, drawn conditional on the true default outcome. Used only for the roll-rate table. It is post-origination information and must never be a model input. | `current`, `1-30`, `31-90`, `90+`, `not_booked` |
| `dpd_bucket_12m` | string | Monitoring only | Same construction at 12 months. The 6m-to-12m transition is simulated, not observed account behaviour, so roll rates demonstrate the monitoring method, not real cure/roll behaviour. | `current`, `1-30`, `31-90`, `90+`, `not_booked` |

## Expected risk direction of model inputs

Stated before looking at fitted coefficients, so a sign flip in the fitted
scorecard is a finding to explain, not something to rationalise afterwards.
Direction refers to the effect on PD as the feature increases, holding the
rest fixed, as encoded in the synthetic `true_pd` logic.

| Feature | Expected direction | Reason |
|---|---|---|
| `utilisation` | Increases PD | Revolving stress and dependence on credit |
| `enquiries_6m` | Increases PD | Credit hunger / recent credit seeking |
| `dpd_30_12m` | Increases PD | Recent payment difficulty |
| `dpd_90_24m` | Increases PD, strongly | Severe past delinquency |
| `debt_burden_ratio` | Increases PD | Affordability headroom shrinks |
| `monthly_income` | Decreases PD | Greater repayment capacity (log-scaled in the generator) |
| `employment_tenure_months` | Decreases PD | Income continuity |
| `bureau_tenure_months` | Decreases PD | Longer observed credit history |
| `income_stability` | Decreases PD | Regular income services instalments more reliably |
| `loan_amount` | No direct effect in the generator | Acts only through `emi` and therefore `debt_burden_ratio`; any fitted effect is indirect and should be interpreted with care |
| `loan_tenure_months` | No direct effect in the generator | Acts only through `emi`; longer tenure lowers the instalment but lengthens exposure, and only the first effect is simulated |
| `segment` | `thin_file` and `self_employed` higher PD | Explicit segment offsets in the generator, plus indirect effects through income and tenure |

## Assumptions and known limitations

1. **Synthetic default logic is invented.** Coefficients in `true_pd` are
   plausible, not estimated from any portfolio. Metrics in this repo prove
   pipeline quality and judgement, not real-world predictive performance.
2. **No outcome maturity or censoring.** Every approved applicant has a fully
   observed 12-month outcome, including the most recent out-of-time months.
   A real book would have immature cohorts, and training/evaluation windows
   would need a performance-window lag. This is the largest realism gap in
   the evaluation design.
3. **No missing values, duplicates or data errors.** Real application and
   bureau feeds have all three. The pipeline therefore does not yet
   demonstrate imputation, deduplication or data-quality rejection rules.
4. **Correlations are structural, not discovered.** Enquiries and DPD counts
   are generated from utilisation, and severe DPD from mild DPD. Feature
   importance and IV rankings partly reflect this construction.
5. **Macro drift is a single ramp.** From month 19 (Jul 2024) a macro-stress
   term rises linearly to +0.22 on the default logit by the end of the
   window. It exists to make out-of-time monitoring meaningful; it is not
   calibrated to any economy, and there is no downturn/recovery cycle.
6. **Legacy policy is a score plus two hard rules.** Real policy also uses
   employer category, salary transfer, cheque returns, existing-customer
   behaviour and manual review. The Gaussian noise in `legacy_score` stands
   in for all of that, crudely.
7. **Approval equals booking.** No take-up rate, no disbursement lag, no
   early-settlement or prepayment, and no exposure/LGD modelling. This is a
   PD project only; it says nothing about loss given default.
8. **One fixed interest rate (11%).** No risk-based pricing, so the feedback
   loop between price, affordability and default is absent.
9. **Segment is the only fairness slice.** It is a synthetic modelling
   segment, not a protected attribute. Approval-rate differences by segment
   are reported for monitoring discipline, not as a fairness conclusion.
10. **No fraud, first-payment default or collections effects.** All defaults
    come from the same `true_pd` mechanism.

## What would need to change with real bureau data

For a UAE (AECB) or Saudi (SIMAH) portfolio, the structure transfers but
none of the numbers do. Before any real use, the following would need
mapping and validation with the data owner: field definitions and enquiry
windows, DPD bucket definitions and the governed default definition, bureau
score calibration, salary-transfer and employer-category fields, cheque
return history, verified versus declared income, existing-obligation
coverage (including buy-now-pay-later and credit cards held elsewhere),
outcome maturity rules, and local policy hard rules. Until then, every
number in this repo should be read as "method demonstration", not as an
estimate for any real market.
