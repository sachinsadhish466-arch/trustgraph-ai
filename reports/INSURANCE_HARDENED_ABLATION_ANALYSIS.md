# Insurance Hardened-Ablation Investigation Report (Task 2)

- **Dataset:** `data/raw/insurance/generated/insurance_claims_100k.parquet` (N=100,000, Train=60,000, Val=20,000, Test=20,000, Test Fraud Rate=19.99%)
- **Methodology:** Chronological 60/20/20 split by `claim_date`; train-only one-hot encoding & scaling; validation-only threshold tuning & Isotonic calibration; untouched test evaluation.

## 1. Decision-Time Provenance Findings for Investigated Indicators
| Column | Provenance | Actual Availability | Empirical Fraud Rate by Flag Value |
|---|---|---|---|
| `suspicious_documents` | `investigation_derived` | `adjuster_siu_review (un-timestamped)` | `No`: 13.59%, `Yes`: 92.94% |
| `inconsistent_statements` | `investigation_derived` | `adjuster_interview_review` | `No`: 17.04%, `Yes`: 50.24% |
| `identity_verified` | `pre_decision_conditional` | `intake_ekyc_if_automated / manual_review_otherwise` | `No`: 69.05%, `Yes`: 15.71% |
| `gps_location_match` | `pre_decision_conditional` | `intake_telematics_api_or_field_inspection` | `No`: 48.71%, `Yes`: 16.12% |
| `repair_shop_verified` | `pre_decision_conditional` | `intake_partner_registry_lookup` | `No`: 28.96%, `Yes`: 18.45% |

### Root Cause of Hardened-Ablation Performance Collapse
Inspecting the upstream MobeenFatimaa generator (`data/raw/insurance/synthetic_claims/scripts/generate_dataset.py` & `constants.py` / `utils.py`) proves:
1. Every indicator (`suspicious_documents` `p=0.08`, `inconsistent_statements` `p=0.09`, `identity_verified='No'` `p=0.08`, `gps_location_match='No'` `p=0.12`, `repair_shop_verified='No'` `p=0.15`, financials, vehicle attributes) is sampled **independently**.
2. The binary label `fraudulent` is computed as `(weighted_sum + N(0, 4)) >= 22`, where **3 review booleans supply 60 out of 127 total weight points**: `suspicious_documents=+25`, `identity_verified='No'=+20`, `inconsistent_statements=+15`.
3. Because `suspicious_documents` and `inconsistent_statements` are `investigation_derived` adjuster/SIU outputs unavailable before scoring (and `identity_verified` is `pre_decision_conditional` only if automated eKYC completes at intake), removing them leaves only independent i.i.d. lower-weight attributes (`delayed_reporting=+10`, `no_police_report=+10`, `multiple_claims=+10`, `night=+8`, `high_amount=+8`). Thus the collapse in Experiment B (`F1 ~0.41`) and Experiment E (`F1 ~0.42`) is an **intrinsic property of the i.i.d. synthetic generator**, NOT a pipeline bug.

## 2. Comparative Experimental Results (A–E)
| Experiment | LightGBM Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A_pre_decision_with_automated_checks` | 0.8557 | 0.6822 | 0.5211 | 0.5909 | 0.7968 | 0.6615 | 0.0607 | 0.1481 | **BLOCKED** |
| `B_behavioral_transactional_only` | 0.7332 | 0.3503 | 0.3908 | 0.3695 | 0.6296 | 0.3240 | 0.1812 | 0.2182 | **BLOCKED** |
| `C_document_metadata_audit` | 0.8682 | 0.8444 | 0.4181 | 0.5593 | 0.7443 | 0.5572 | 0.0192 | 0.1652 | **BLOCKED** |
| `D_identity_consistency_audit` | 0.8002 | 0.5003 | 0.6647 | 0.5709 | 0.7839 | 0.5976 | 0.1659 | 0.1655 | **BLOCKED** |
| `E_strict_zero_review_pre_decision` | 0.6930 | 0.3311 | 0.5246 | 0.4060 | 0.6441 | 0.3482 | 0.2649 | 0.2143 | **BLOCKED** |

### Detail: `A_pre_decision_with_automated_checks`
- Description: Verified pre-decision intake + automated eKYC/telematics/garage API checks (excludes suspicious_documents, inconsistent_statements, claim_duration_days, post-decision, protected)
- Promotion Gate: **BLOCKED** (Precision 0.6822 is below 0.80; Recall 0.5211 is below 0.80; F1-score 0.5909 is below 0.80)

| Model | Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Confusion Matrix (TN/FP/FN/TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `logistic_regression` | 0.8544 | 0.6832 | 0.5064 | 0.5816 | 0.7953 | 0.6433 | 0.0587 | 0.1710 | 15062/939/1974/2025 |
| `random_forest` | 0.8458 | 0.6328 | 0.5456 | 0.5860 | 0.7971 | 0.6489 | 0.0791 | 0.1805 | 14735/1266/1817/2182 |
| `xgboost` | 0.8541 | 0.6725 | 0.5274 | 0.5912 | 0.7983 | 0.6598 | 0.0642 | 0.1518 | 14974/1027/1890/2109 |
| `lightgbm` | 0.8557 | 0.6822 | 0.5211 | 0.5909 | 0.7968 | 0.6615 | 0.0607 | 0.1481 | 15030/971/1915/2084 |
| `lightgbm_calibrated` | 0.8556 | 0.6811 | 0.5219 | 0.5910 | 0.7964 | 0.6444 | 0.0611 | 0.1061 | 15024/977/1912/2087 |

Top SHAP Drivers (Validation Sample): `identity_verified_Yes` (0.4748), `gps_location_match_Yes` (0.41923), `claim_submitted_at_night_Yes` (0.26014), `repair_shop_verified_Yes` (0.15908), `police_report_Yes` (0.14791), `reporting_delay_days` (0.12198)

### Detail: `B_behavioral_transactional_only`
- Description: Financial, policy, and submission-timing behavioral features only (zero manual review or external lookup indicators)
- Promotion Gate: **BLOCKED** (Accuracy 0.7332 does not exceed 0.85; Precision 0.3503 is below 0.80; Recall 0.3908 is below 0.80; F1-score 0.3695 is below 0.80)

| Model | Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Confusion Matrix (TN/FP/FN/TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `logistic_regression` | 0.7250 | 0.3474 | 0.4271 | 0.3831 | 0.6376 | 0.3308 | 0.2005 | 0.2261 | 12792/3209/2291/1708 |
| `random_forest` | 0.7297 | 0.3506 | 0.4131 | 0.3793 | 0.6348 | 0.3230 | 0.1912 | 0.2220 | 12941/3060/2347/1652 |
| `xgboost` | 0.7328 | 0.3476 | 0.3838 | 0.3648 | 0.6330 | 0.3226 | 0.1801 | 0.2213 | 13120/2881/2464/1535 |
| `lightgbm` | 0.7332 | 0.3503 | 0.3908 | 0.3695 | 0.6296 | 0.3240 | 0.1812 | 0.2182 | 13102/2899/2436/1563 |
| `lightgbm_calibrated` | 0.7276 | 0.3468 | 0.4101 | 0.3758 | 0.6290 | 0.3099 | 0.1931 | 0.1522 | 12912/3089/2359/1640 |

Top SHAP Drivers (Validation Sample): `claim_submitted_at_night_Yes` (0.22108), `reporting_delay_days` (0.09984), `previous_claims` (0.09724), `claim_amount` (0.09342), `repair_cost` (0.05783), `policy_tenure_days` (0.04247)

### Detail: `C_document_metadata_audit`
- Description: Document & police report indicators only (contains investigation-derived suspicious_documents; audit sensitivity only)
- Promotion Gate: **BLOCKED** (Sensitivity/Investigation-derived audit set — ineligible for production promotion; Recall 0.4181 is below 0.80; F1-score 0.5593 is below 0.80)

| Model | Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Confusion Matrix (TN/FP/FN/TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `logistic_regression` | 0.8682 | 0.8444 | 0.4181 | 0.5593 | 0.7443 | 0.5572 | 0.0192 | 0.1650 | 15693/308/2327/1672 |
| `random_forest` | 0.8682 | 0.8444 | 0.4181 | 0.5593 | 0.7443 | 0.5572 | 0.0192 | 0.1651 | 15693/308/2327/1672 |
| `xgboost` | 0.8682 | 0.8444 | 0.4181 | 0.5593 | 0.7443 | 0.5572 | 0.0192 | 0.1652 | 15693/308/2327/1672 |
| `lightgbm` | 0.8682 | 0.8444 | 0.4181 | 0.5593 | 0.7443 | 0.5572 | 0.0192 | 0.1652 | 15693/308/2327/1672 |
| `lightgbm_calibrated` | 0.8682 | 0.8444 | 0.4181 | 0.5593 | 0.7443 | 0.5572 | 0.0192 | 0.1097 | 15693/308/2327/1672 |

Top SHAP Drivers (Validation Sample): `suspicious_documents_Yes` (0.65452), `police_report_Yes` (0.2526), `delayed_reporting_Yes` (0.15112)

### Detail: `D_identity_consistency_audit`
- Description: Identity, GPS, repair verification, and statement consistency only (contains investigation-derived inconsistent_statements; audit sensitivity only)
- Promotion Gate: **BLOCKED** (Sensitivity/Investigation-derived audit set — ineligible for production promotion; Accuracy 0.8002 does not exceed 0.85; Precision 0.5003 is below 0.80; Recall 0.6647 is below 0.80; F1-score 0.5709 is below 0.80)

| Model | Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Confusion Matrix (TN/FP/FN/TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `logistic_regression` | 0.8002 | 0.5003 | 0.6647 | 0.5709 | 0.7844 | 0.5955 | 0.1659 | 0.1679 | 13346/2655/1341/2658 |
| `random_forest` | 0.8002 | 0.5003 | 0.6647 | 0.5709 | 0.7839 | 0.5980 | 0.1659 | 0.1654 | 13346/2655/1341/2658 |
| `xgboost` | 0.8002 | 0.5003 | 0.6647 | 0.5709 | 0.7839 | 0.5983 | 0.1659 | 0.1654 | 13346/2655/1341/2658 |
| `lightgbm` | 0.8002 | 0.5003 | 0.6647 | 0.5709 | 0.7839 | 0.5976 | 0.1659 | 0.1655 | 13346/2655/1341/2658 |
| `lightgbm_calibrated` | 0.8075 | 0.5156 | 0.6199 | 0.5630 | 0.7835 | 0.5756 | 0.1456 | 0.1149 | 13672/2329/1520/2479 |

Top SHAP Drivers (Validation Sample): `gps_location_match_Yes` (0.4858), `identity_verified_Yes` (0.47075), `inconsistent_statements_Yes` (0.39125), `repair_shop_verified_Yes` (0.18092), `witnesses` (0.02986)

### Detail: `E_strict_zero_review_pre_decision`
- Description: Strict pre-decision intake excluding ALL manual-review, investigation-derived, conditional KYC/GPS, post-decision, and protected features
- Promotion Gate: **BLOCKED** (Accuracy 0.693 does not exceed 0.85; Precision 0.3311 is below 0.80; Recall 0.5246 is below 0.80; F1-score 0.406 is below 0.80)

| Model | Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Confusion Matrix (TN/FP/FN/TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `logistic_regression` | 0.6926 | 0.3319 | 0.5304 | 0.4083 | 0.6451 | 0.3489 | 0.2668 | 0.2339 | 11732/4269/1878/2121 |
| `random_forest` | 0.7035 | 0.3378 | 0.5031 | 0.4042 | 0.6443 | 0.3468 | 0.2465 | 0.2225 | 12057/3944/1987/2012 |
| `xgboost` | 0.7021 | 0.3335 | 0.4906 | 0.3971 | 0.6407 | 0.3404 | 0.2450 | 0.2134 | 12080/3921/2037/1962 |
| `lightgbm` | 0.6930 | 0.3311 | 0.5246 | 0.4060 | 0.6441 | 0.3482 | 0.2649 | 0.2143 | 11762/4239/1901/2098 |
| `lightgbm_calibrated` | 0.7008 | 0.3359 | 0.5081 | 0.4045 | 0.6445 | 0.3286 | 0.2510 | 0.1495 | 11984/4017/1967/2032 |

Top SHAP Drivers (Validation Sample): `claim_submitted_at_night_Yes` (0.22272), `police_report_Yes` (0.12927), `claim_amount` (0.11203), `reporting_delay_days` (0.10196), `previous_claims` (0.09651), `accident_severity_Moderate` (0.06502)