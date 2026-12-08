# Model Card — TRUSTGRAPH AI Risk Models

## Model Scope & Intended Use
- **Models**: `banking_fraud`, `money_mule`, `insurance_fraud`, `duplicate_claims`, `lending_anomaly`.
- **Architecture**: Hybrid ensemble combining calibrated LightGBM (`IsotonicRegression` on validation split), XGBoost, Isolation Forest anomaly score, deterministic business rules, and graph structural signals.
- **Intended Users**: Authorized Fraud Analysts, Senior Investigators, SIU teams, and Risk Managers.
- **Prohibited Use**: Models **must never** autonomously freeze accounts, reject insurance claims, deny credit, or submit regulatory filings. All high-risk outputs are advisory indicators requiring human verification.

## Training & Evaluation Protocol
- **Chronological Splitting**: 60% train / 20% validation / 20% independent holdout test ordered strictly by timestamp.
- **Zero Future Leakage**: Behavioral velocity and graph degree features at row `i` are computed strictly from events `< i`.
- **Promotion Gate**: Automated promotion to `APPROVED` requires test accuracy `> 0.85`, precision `>= 0.80`, recall `>= 0.80`, and F1 `>= 0.80`.
- **Fairness Governance**: Protected personal characteristics (gender, religion, caste, ethnicity, marital status) are excluded by schema and verified in automated unit tests.
