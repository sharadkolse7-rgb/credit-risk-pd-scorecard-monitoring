# Credit Risk PD Scorecard + Monitoring

[![CI](https://github.com/sharadkolse7-rgb/credit-risk-pd-scorecard-monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/sharadkolse7-rgb/credit-risk-pd-scorecard-monitoring/actions/workflows/ci.yml)

End-to-end probability-of-default (PD) scorecard portfolio project by **Sharad Kolse**: synthetic application data, SQL feature mart examples, WOE/logistic scorecard, gradient-boosting challenger, reject inference, cutoff policy, fairness checks, monitoring artifacts, FastAPI scoring service and Streamlit dashboard.

**Live demo:** https://credit-risk-pd-monitoring-sharad.streamlit.app/

> **Data honesty:** every record is synthetic and generated in this repo. No real customer data, bureau data, AECB data, SIMAH data or employer data is used. This is a portfolio demonstration, not a lending decision system.

## Business problem

A lender wants to approve more good applicants without letting bad rate drift. The project answers four practical questions:

1. Which applicants are likely to default in 12 months?
2. What cutoff gives an acceptable approval-rate versus bad-rate trade-off?
3. Why was an applicant declined or sent to manual review?
4. Is the score still stable out-of-time, by segment, vintage and DPD roll-rate?

## Recruiter doubt answered

**Doubt:** “Can this candidate build production-style credit-risk modelling, or only notebooks?”

**Proof in this repo:** time-based train/test/out-of-time validation, approved-only outcome labels, reject inference for selection bias, WOE/IV scorecard with points scaling, champion-challenger comparison, calibration and decile bad capture, cutoff policy table, PSI/drift monitoring, vintage and roll-rate tables, segment fairness check, decline reason codes, tested scoring API and dashboard.

## Architecture

```mermaid
flowchart LR
    A[Synthetic applications] --> B[SQL feature mart examples]
    B --> C[Time split: train / test / OOT]
    C --> D[WOE + IV]
    D --> E[Champion: logistic scorecard]
    C --> F[Challenger: HistGradientBoosting]
    E --> G[Reject inference augmentation]
    G --> H[Retrained scorecard comparison]
    E --> I[Cutoff policy + reason codes]
    E --> J[Monitoring: PSI, vintage, roll-rate, fairness]
    E --> K[FastAPI /score]
    E --> L[Streamlit dashboard]
    J --> M[results/*.csv, summary.json, monitoring_report.md]
```

## Synthetic data design

60,000 applications from Jan 2023 to Jun 2025. Features include segment, income, employment tenure, bureau tenure, utilisation, enquiries, 30+ and 90+ DPD history, existing obligations, loan amount/tenure, EMI-based debt burden ratio and income stability.

Default probability is driven by sensible risk logic: higher utilisation, enquiries, delinquency and debt burden increase PD; income, tenure, bureau history and income stability reduce PD. A legacy policy approves about 37.1% of applicants. Outcomes are observed only for approved/booked applicants, which creates the real selection-bias problem that reject inference is meant to address.

Splits are time-based, not random:

| Split | Months | Applicants | Booked bad rate |
|---|---|---:|---:|
| Train | Jan 2023-Jun 2024 | 35,944 | 7.15% |
| Test | Jul 2024-Dec 2024 | 12,150 | 6.95% |
| Out-of-time | Jan 2025-Jun 2025 | 11,906 | 7.64% |

## Models

- **Champion:** WOE binning + logistic regression, scaled to score points. Score 600 at 50:1 good:bad odds, 50 points to double the odds.
- **Challenger:** scikit-learn `HistGradientBoostingClassifier`. This is labelled honestly; it is **not XGBoost**.
- **Reject inference:** parceling/augmentation. Rejected applicants enter training twice with fractional weights equal to model PD for the bad copy and 1-PD for the good copy, scaled by 0.5. This does not create true labels; it reduces approval-selection bias and is compared against the champion.
- **Explainability:** WOE/logistic contribution reason codes plus permutation importance for the challenger. SHAP is not claimed.

## Results from the committed run

Booked-account metrics. OOT booked metrics are still selection-biased because rejected applicants have no observed outcome.

| Model | Split | AUC | Gini | KS | Mean PD | Bad rate |
|---|---|---:|---:|---:|---:|---:|
| Champion WOE logistic | Train | 0.6999 | 0.3997 | 0.2903 | 7.14% | 7.15% |
| Champion WOE logistic | Test | 0.6743 | 0.3487 | 0.2709 | 7.31% | 6.95% |
| Champion WOE logistic | OOT | 0.7027 | 0.4055 | 0.3236 | 7.17% | 7.64% |
| Challenger HistGradientBoosting | OOT | 0.6942 | 0.3883 | 0.2895 | 7.13% | 7.64% |
| Champion + reject inference | OOT | 0.6929 | 0.3857 | 0.3086 | 7.16% | 7.64% |

Score PSI train versus OOT: **0.0015**, stable in this synthetic run.

Top IV features: utilisation 0.1042, enquiries 0.0978, segment 0.0915, employment tenure 0.0781, bureau tenure 0.0701.

Cutoff policy on OOT applicants:

| PD cutoff | Approval rate, all applicants | Accepted booked bad rate |
|---:|---:|---:|
| 3% | 8.0% | 1.91% |
| 5% | 20.6% | 3.21% |
| 8% | 39.6% | 4.81% |
| 10% | 49.7% | 5.50% |
| 15% | 67.3% | 6.36% |
| 20% | 78.1% | 7.18% |

## Calibration (out-of-time)

![Calibration chart: mean predicted PD versus observed bad rate by band, with 95% Wilson intervals](docs/assets/calibration_oot.svg)

Generated chart from `results/calibration_oot.csv` (not a dashboard
screenshot; the live dashboard plots the same data). Booked OOT:
333 observed bads against 312.5 expected (O/E 1.07), ECE 1.00
percentage point. Nine of ten bands are consistent with binomial
noise, but the band just below the 8% approve cutoff (mean PD 7.53%)
observed an 11.01% bad rate, O/E 1.46, the only band outside its 95%
Wilson interval. Method comparison and production next steps:
[docs/calibration.md](docs/calibration.md).

Generated artifacts are in `results/`: model metrics, calibration, decile bad capture, cutoff policy, feature PSI, vintage, roll-rate, fairness by segment, permutation importance, summary JSON and monitoring report.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python scripts/run_pipeline.py
pytest -q
```

Dashboard:

```bash
streamlit run app.py
```

API:

```bash
PYTHONPATH=src uvicorn api.main:app --reload
```

Docker API:

```bash
docker build -t pd-scorecard-api .
docker run -p 8000:8000 pd-scorecard-api
```

## API example

Request:

```bash
curl -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{"segment":"salaried_mass","monthly_income":8500,"employment_tenure_months":42,"bureau_tenure_months":72,"utilisation":0.42,"enquiries_6m":2,"dpd_30_12m":0,"dpd_90_24m":0,"loan_amount":60000,"loan_tenure_months":36,"debt_burden_ratio":0.38,"income_stability":0.82}'
```

Response from the local run:

```json
{
  "pd": 0.0718,
  "score": 502,
  "decision": "approve",
  "reason_codes": [
    {"feature": "utilisation", "reason": "High revolving utilisation", "contribution": 0.2663},
    {"feature": "enquiries_6m", "reason": "Many recent credit enquiries", "contribution": 0.1724}
  ]
}
```

Decision bands in the demo API: approve at PD <= 8%, manual review at PD <= 15%, decline above 15%. A real lender would set bands from loss, capital, operations capacity and policy, not from this demo.

## Monitoring included

- Score PSI and feature PSI, train versus OOT
- Calibration by PD band
- Decile bad capture: riskiest OOT decile captures 27.0% of bads; riskiest three deciles capture 55.0%
- Vintage bad rate by application month
- Roll-rate table from 6-month to 12-month DPD bucket
- Fairness/segment table: approval rate, mean PD, mean score and observed booked bad rate by segment
- Champion versus challenger versus reject-inference model

## Interview talking points

1. **Why time split?** Random split leaks future behaviour into training and overstates performance. Credit models must survive out-of-time drift.
2. **Why WOE logistic as champion?** It is monotonic, explainable, stable and easy to govern. The challenger must beat it out-of-time, not only in train.
3. **Why reject inference?** Training only on approved applicants teaches the model the old policy, not the full applicant population.
4. **Why cutoff table?** AUC does not approve loans. Policy needs approval rate, bad rate and manual-review capacity at each cutoff.
5. **What would change with real AECB/SIMAH data?** Field definitions, bureau score calibration, enquiry windows, DPD buckets, salary-transfer behaviour, cheque returns, employer category and local policy rules would need mapping and validation. The modelling and monitoring structure transfers; the coefficients would not.
6. **What is the biggest limitation?** Synthetic default logic is invented. Metrics prove pipeline quality and judgement, not real portfolio performance.

## Limitations

- Synthetic data only; no claim about UAE, Saudi, AECB or SIMAH performance.
- Reject inference uses model-implied fractional labels, so it can reinforce champion bias if used blindly.
- Fairness check is by synthetic segment only; it is not a legal fairness assessment.
- API/dashboard are demos without authentication, audit logging, model registry or production controls.
- Free-tier deployment may sleep; the repo and results remain the main proof.

## Repo map

```text
app.py                         Streamlit dashboard
api/main.py                    FastAPI scoring service
sql/                           DuckDB-compatible feature mart and monitoring SQL
src/pd_scorecard/              data generation, WOE, models, metrics, monitoring, pipeline, scoring
scripts/run_pipeline.py        end-to-end run
tests/                         pytest tests
results/                       small generated CSV/JSON/markdown artifacts
docs/model_card.md             model card
docs/data_dictionary.md        every generated column, its role, leakage rules and assumptions
docs/calibration.md            calibration method, OOT findings and next steps
docs/assets/calibration_oot.svg calibration chart generated from results/calibration_oot.csv
scripts/make_calibration_chart.py regenerates the calibration chart (stdlib only)
Dockerfile                     API container
```
