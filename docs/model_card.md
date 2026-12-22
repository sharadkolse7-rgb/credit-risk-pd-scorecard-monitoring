# Model card

- Purpose: portfolio demonstration of PD scorecard development, reject inference and monitoring.
- Data: synthetic applications generated in `src/pd_scorecard/data_generation.py`.
- Not used: real customer data, bureau data, AECB data, SIMAH data, employer data.
- Champion: WOE + logistic regression, points-scaled.
- Challenger: sklearn HistGradientBoostingClassifier. It is not XGBoost.
- Explainability: WOE reason codes and permutation importance. SHAP is not claimed.
- Main limitation: synthetic default logic is invented, so metrics prove pipeline quality, not real-world performance.
