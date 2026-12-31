# Monitoring report (synthetic data)

## Champion vs challenger (OOT)

- Champion: AUC 0.7027, Gini 0.4055, KS 0.3236
- Challenger (HistGradientBoosting): AUC 0.6942, Gini 0.3883, KS 0.2895
- Score PSI train vs OOT: 0.0015 ( <0.10 stable, 0.10-0.25 investigate, >0.25 material shift )
- Calibration OOT: observed/expected bads 1.0655, ECE 0.01, worst band gap 0.0347, 1 of 10 bands with mean PD outside the 95% Wilson interval (see docs/calibration.md)

See CSV files in this folder for calibration, deciles, cutoff policy, feature PSI, vintage, roll-rate and fairness tables.
