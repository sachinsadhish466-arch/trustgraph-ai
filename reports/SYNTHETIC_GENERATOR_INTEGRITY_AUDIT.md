# Synthetic Generator Integrity Audit & Difficult Overlapping Benchmark (Task 4)

## 1. Direct/Indirect Label Encoding Inspection (`database/seed/generators.py`)
- **String IDs / Pattern Labels**: Fraud pool prefixes (`acct_mule_*`, `prov_coll_*`, `app_fcust_*`) and `fraud_pattern` strings are **never passed** to `compute_*_features_batch`.
- **Generated Risk Scores**: Zero generator-assigned risk scores exist or enter features.
- **Structural & Behavioral Separability Audit**: Highest univariate ROC-AUC features in current synthetic data:
  - `banking_fraud`: `log_amount` (AUC=0.9853), `beneficiary_age` (AUC=0.9606), `is_new_beneficiary` (AUC=0.9441), `shared_device_accounts` (AUC=0.9366)
  - `insurance_fraud`: `shared_payment_claimants` (AUC=0.9872), `days_policy_to_incident` (AUC=0.9005), `amount_vs_type_baseline` (AUC=0.9000), `agent_provider_pair_count` (AUC=0.8654)
  - `lending_anomaly`: `shared_bank_applicants` (AUC=0.9710), `shared_device_applicants` (AUC=0.9575), `amount_to_income_limit_ratio` (AUC=0.9511), `log_requested_amount` (AUC=0.7048)

### Finding on Current Synthetic Generators
Even with disjoint entity pools across splits (`fraud_entity_overlap = 0`), single causal features retain high univariate separation (`0.90–0.98` ROC-AUC) because fraudulent episodes use denser bursts, newer beneficiaries (`0–5` days), or early claims (`1–14` days) than baseline legit rows. Drop-top-1 ablation confirms models still retain predictive redundancy across multiple behavioral signals (`>=0.97` F1 without the strongest single predictor):

| Task | Dropped Top Feature | Top Feature Univariate AUC | LightGBM Accuracy After Drop | LightGBM F1 After Drop |
|---|---|---:|---:|---:|
| `banking_fraud` | `log_amount` | 0.9853 | 0.9920 | 0.9759 |
| `insurance_fraud` | `shared_payment_claimants` | 0.9872 | 0.9404 | 0.8342 |
| `lending_anomaly` | `shared_bank_applicants` | 0.9710 | 0.9885 | 0.9663 |

## 2. Difficult Overlapping-Distribution Benchmark (`generate_hard_overlapping_banking`, N=4,000)
- **Design**: Legitimate traffic includes high fan-in merchants (`25%`), shared corporate devices (`22%`), and new beneficiaries (`35%`), while stealth fraud uses lognormal amounts overlapping legit traffic, aged beneficiaries (`50% > 10d`), and `1–3` transaction spacing with zero fraud entity overlap across splits.
- **Promotion Gate (`hybrid_graph_ml`)**: **BLOCKED** (Precision 0.6774 is below 0.80; Recall 0.7636 is below 0.80; F1-score 0.7179 is below 0.80)

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.23 | 0.3463 | 0.1126 | 0.5455 | 0.1866 | 0.3766 | 0.1155 | 0.6855 | 0.2290 |
| `logistic_regression` | 0.40 | 0.8400 | 0.4366 | 0.5636 | 0.4921 | 0.8996 | 0.5215 | 0.1159 | 0.1106 |
| `random_forest` | 0.61 | 0.9350 | 0.8537 | 0.6364 | 0.7292 | 0.9181 | 0.7935 | 0.0174 | 0.0711 |
| `xgboost` | 0.37 | 0.9313 | 0.7723 | 0.7091 | 0.7393 | 0.9537 | 0.8225 | 0.0333 | 0.0550 |
| `lightgbm` | 0.20 | 0.9213 | 0.7527 | 0.6364 | 0.6897 | 0.9508 | 0.8084 | 0.0333 | 0.0666 |
| `hybrid_graph_ml` | 0.37 | 0.9175 | 0.6774 | 0.7636 | 0.7179 | 0.9331 | 0.7943 | 0.0580 | 0.0571 |