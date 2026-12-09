# ML Evaluation Report (Measured Chronological Holdout Results)

Every metric below is measured on an independent chronological 20% holdout test split.
Thresholds were tuned strictly on the 20% validation split.

## Task: `banking_fraud` (Banking)
- Split Sizes: Train=3000, Validation=1000, Test=1000
- Promotion Gate (>85% Acc, >=80% P/R/F1): **PASSED**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.8280 | 0.4856 | 0.8232 | 0.6109 | 0.8416 | 0.5718 | 0.1711 | 0.1037 |
| `logistic_regression` | 0.9960 | 0.9878 | 0.9878 | 0.9878 | 0.9966 | 0.9884 | 0.0024 | 0.0061 |
| `random_forest` | 0.9960 | 0.9878 | 0.9878 | 0.9878 | 0.9968 | 0.9834 | 0.0024 | 0.0064 |
| `xgboost` | 0.9960 | 0.9878 | 0.9878 | 0.9878 | 0.9975 | 0.9814 | 0.0024 | 0.0044 |
| `lightgbm` | 0.9960 | 0.9878 | 0.9878 | 0.9878 | 0.9971 | 0.9714 | 0.0024 | 0.0040 |
| `lightgbm_tabular_ablation` | 0.9950 | 0.9818 | 0.9878 | 0.9848 | 0.9964 | 0.9792 | 0.0036 | 0.0046 |
| `hybrid_graph_ml` | 0.9960 | 0.9878 | 0.9878 | 0.9878 | 0.9973 | 0.9918 | 0.0024 | 0.0064 |

Top Features (LightGBM Gain):
- `log_amount`: 1017.0
- `time_since_last_tx_hours`: 790.0
- `amount_vs_sender_avg`: 701.0
- `beneficiary_age`: 640.0
- `shared_ip_accounts`: 557.0
- `shared_device_accounts`: 524.0

## Task: `money_mule` (Banking)
- Split Sizes: Train=3000, Validation=1000, Test=1000
- Promotion Gate (>85% Acc, >=80% P/R/F1): **PASSED**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.9380 | 0.5625 | 0.3971 | 0.4655 | 0.8360 | 0.4127 | 0.0225 | 0.1016 |
| `logistic_regression` | 0.9710 | 0.7143 | 0.9559 | 0.8176 | 0.9929 | 0.9092 | 0.0279 | 0.0330 |
| `random_forest` | 0.9760 | 0.7558 | 0.9559 | 0.8442 | 0.9941 | 0.8967 | 0.0225 | 0.0227 |
| `xgboost` | 0.9830 | 0.8493 | 0.9118 | 0.8794 | 0.9959 | 0.9374 | 0.0118 | 0.0150 |
| `lightgbm` | 0.9850 | 0.8354 | 0.9706 | 0.8980 | 0.9960 | 0.9384 | 0.0139 | 0.0134 |
| `lightgbm_tabular_ablation` | 0.9750 | 0.7471 | 0.9559 | 0.8387 | 0.9911 | 0.8655 | 0.0236 | 0.0226 |
| `hybrid_graph_ml` | 0.9850 | 0.8354 | 0.9706 | 0.8980 | 0.9962 | 0.9385 | 0.0139 | 0.0141 |

Top Features (LightGBM Gain):
- `log_amount`: 1142.0
- `shared_device_accounts`: 817.0
- `shared_ip_accounts`: 733.0
- `receiver_unique_senders`: 585.0
- `time_since_last_tx_hours`: 545.0
- `beneficiary_age`: 541.0

## Task: `insurance_fraud` (Insurance)
- Split Sizes: Train=1560, Validation=520, Test=520
- Promotion Gate (>85% Acc, >=80% P/R/F1): **PASSED**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.9635 | 0.9726 | 0.8068 | 0.8820 | 0.9810 | 0.9335 | 0.0046 | 0.0475 |
| `logistic_regression` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0042 |
| `random_forest` | 0.9962 | 0.9886 | 0.9886 | 0.9886 | 0.9998 | 0.9991 | 0.0023 | 0.0072 |
| `xgboost` | 0.9962 | 1.0000 | 0.9773 | 0.9885 | 0.9999 | 0.9995 | 0.0000 | 0.0036 |
| `lightgbm` | 0.9962 | 1.0000 | 0.9773 | 0.9885 | 1.0000 | 1.0000 | 0.0000 | 0.0038 |
| `lightgbm_tabular_ablation` | 0.9596 | 0.8526 | 0.9205 | 0.8852 | 0.9909 | 0.9559 | 0.0324 | 0.0292 |
| `hybrid_graph_ml` | 0.9981 | 1.0000 | 0.9886 | 0.9943 | 1.0000 | 1.0000 | 0.0000 | 0.0040 |

Top Features (LightGBM Gain):
- `days_policy_to_incident`: 845.0
- `amount_vs_type_baseline`: 802.0
- `log_claim_amount`: 615.0
- `agent_claim_volume`: 576.0
- `shared_payment_claimants`: 459.0
- `days_incident_to_submission`: 396.0

## Task: `duplicate_claims` (Insurance)
- Split Sizes: Train=1560, Validation=520, Test=520
- Promotion Gate (>85% Acc, >=80% P/R/F1): **PASSED**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.9423 | 0.3611 | 0.6500 | 0.4643 | 0.9093 | 0.3416 | 0.0460 | 0.0607 |
| `logistic_regression` | 0.9615 | 0.5000 | 0.6500 | 0.5652 | 0.9782 | 0.7705 | 0.0260 | 0.0449 |
| `random_forest` | 0.9904 | 0.8571 | 0.9000 | 0.8780 | 0.9960 | 0.9292 | 0.0060 | 0.0125 |
| `xgboost` | 0.9846 | 0.8333 | 0.7500 | 0.7895 | 0.9908 | 0.8917 | 0.0060 | 0.0134 |
| `lightgbm` | 0.9865 | 0.8421 | 0.8000 | 0.8205 | 0.9874 | 0.8846 | 0.0060 | 0.0131 |
| `lightgbm_tabular_ablation` | 0.9904 | 1.0000 | 0.7500 | 0.8571 | 0.9740 | 0.8257 | 0.0000 | 0.0105 |
| `hybrid_graph_ml` | 0.9865 | 0.8421 | 0.8000 | 0.8205 | 0.9270 | 0.8369 | 0.0060 | 0.0129 |

Top Features (LightGBM Gain):
- `amount_vs_type_baseline`: 1255.0
- `days_policy_to_incident`: 1089.0
- `agent_claim_volume`: 889.0
- `log_claim_amount`: 740.0
- `shared_payment_claimants`: 606.0
- `provider_claim_volume`: 503.0

## Task: `lending_anomaly` (Lending)
- Split Sizes: Train=1560, Validation=520, Test=520
- Promotion Gate (>85% Acc, >=80% P/R/F1): **PASSED**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.9654 | 0.8750 | 0.9333 | 0.9032 | 0.9877 | 0.9471 | 0.0279 | 0.0378 |
| `logistic_regression` | 0.9865 | 0.9462 | 0.9778 | 0.9617 | 0.9995 | 0.9976 | 0.0116 | 0.0075 |
| `random_forest` | 0.9942 | 0.9780 | 0.9889 | 0.9834 | 0.9978 | 0.9939 | 0.0047 | 0.0083 |
| `xgboost` | 0.9962 | 0.9889 | 0.9889 | 0.9889 | 0.9990 | 0.9966 | 0.0023 | 0.0043 |
| `lightgbm` | 0.9962 | 1.0000 | 0.9778 | 0.9888 | 0.9996 | 0.9982 | 0.0000 | 0.0071 |
| `lightgbm_tabular_ablation` | 0.8885 | 0.6455 | 0.7889 | 0.7100 | 0.9570 | 0.8557 | 0.0907 | 0.0794 |
| `hybrid_graph_ml` | 0.9885 | 0.9468 | 0.9889 | 0.9674 | 0.9993 | 0.9972 | 0.0116 | 0.0080 |

Top Features (LightGBM Gain):
- `amount_to_income_limit_ratio`: 1584.0
- `log_requested_amount`: 1008.0
- `introducer_volume`: 890.0
- `shared_bank_applicants`: 502.0
- `shared_device_applicants`: 365.0
- `num_documents`: 149.0

---

## External Dataset Benchmarks (Zero-Leakage Evaluation)

### Split-Isolated Unseen-Network Holdout Check (Zero Train/Val Feature Carry-Over)
| Task | Test N | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `banking_fraud` | 1000 | 0.9970 | 0.9879 | 0.9939 | 0.9909 | 0.9988 | 0.9955 | **PASSED** |
| `money_mule` | 1000 | 0.9820 | 0.8205 | 0.9412 | 0.8767 | 0.9913 | 0.9105 | **PASSED** |
| `insurance_fraud` | 520 | 0.9827 | 0.9158 | 0.9886 | 0.9508 | 0.9996 | 0.9981 | **PASSED** |
| `duplicate_claims` | 520 | 0.9865 | 0.8421 | 0.8000 | 0.8205 | 0.9527 | 0.8382 | **PASSED** |
| `lending_anomaly` | 520 | 0.9769 | 0.8980 | 0.9778 | 0.9362 | 0.9988 | 0.9952 | **PASSED** |

### Independent External Benchmarks (LightGBM vs Baseline)
| Benchmark | Test N | Fraud Rate | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ibm_amlsim_cross_network` | 20000 | 9.02% | 0.9673 | 0.9840 | 0.6480 | 0.7814 | 0.9215 | 0.8069 | **BLOCKED** |
| `external_insurance_100k_pre_decision` | 20000 | 19.99% | 0.9523 | 0.8826 | 0.8780 | 0.8803 | 0.9862 | 0.9498 | **PASSED** |
| `external_insurance_100k_hardened_ablation` | 20000 | 19.99% | 0.7931 | 0.4782 | 0.3816 | 0.4245 | 0.7138 | 0.4921 | **BLOCKED** |
| `free_insurance_sample_2k` | 400 | 8.25% | 0.8800 | 0.3171 | 0.3939 | 0.3514 | 0.7426 | 0.2981 | **BLOCKED** |

> **Governance Note:** Benchmarks marked **BLOCKED** failed the mandatory acceptance threshold (e.g., `ibm_amlsim_cross_network` Recall 0.648 / F1 0.7814 on unseen graph topology; `external_insurance_100k_hardened_ablation` when removing direct document/statement review flags; `free_insurance_sample_2k` limited tabular covariates). Metrics are reported unmodified.
