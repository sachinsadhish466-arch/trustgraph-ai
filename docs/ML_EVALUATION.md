# ML Evaluation Report (Measured Chronological Holdout Results)

Every metric below is measured on an independent chronological 20% holdout test split.
Thresholds were tuned strictly on the 20% validation split.

## Task: `banking_fraud` (Banking)
- Split Sizes: Train=3000, Validation=1000, Test=1000
- Promotion Gate (>85% Acc, >=80% P/R/F1): **PASSED**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.9380 | 0.8720 | 0.7032 | 0.7786 | 0.9347 | 0.7281 | 0.0189 | 0.1018 |
| `logistic_regression` | 0.9960 | 0.9871 | 0.9871 | 0.9871 | 0.9969 | 0.9863 | 0.0024 | 0.0090 |
| `random_forest` | 0.9960 | 0.9871 | 0.9871 | 0.9871 | 0.9971 | 0.9854 | 0.0024 | 0.0069 |
| `xgboost` | 0.9960 | 0.9871 | 0.9871 | 0.9871 | 0.9990 | 0.9931 | 0.0024 | 0.0044 |
| `lightgbm` | 0.9960 | 0.9871 | 0.9871 | 0.9871 | 0.9985 | 0.9922 | 0.0024 | 0.0040 |
| `lightgbm_tabular_ablation` | 0.9960 | 0.9871 | 0.9871 | 0.9871 | 0.9922 | 0.9832 | 0.0024 | 0.0041 |
| `hybrid_graph_ml` | 0.9960 | 0.9871 | 0.9871 | 0.9871 | 0.9973 | 0.9864 | 0.0024 | 0.0064 |

Top Features (LightGBM Gain):
- `log_amount`: 1048.0
- `beneficiary_age`: 677.0
- `time_since_last_tx_hours`: 524.0
- `shared_ip_accounts`: 481.0
- `shared_device_accounts`: 373.0
- `receiver_unique_senders`: 359.0

## Task: `money_mule` (Banking)
- Split Sizes: Train=3000, Validation=1000, Test=1000
- Promotion Gate (>85% Acc, >=80% P/R/F1): **PASSED**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.9190 | 0.5440 | 0.7391 | 0.6267 | 0.9214 | 0.6199 | 0.0628 | 0.1144 |
| `logistic_regression` | 0.9820 | 0.8426 | 0.9891 | 0.9100 | 0.9957 | 0.9410 | 0.0187 | 0.0230 |
| `random_forest` | 0.9740 | 0.9125 | 0.7935 | 0.8488 | 0.9961 | 0.9461 | 0.0077 | 0.0137 |
| `xgboost` | 0.9870 | 0.9072 | 0.9565 | 0.9312 | 0.9980 | 0.9760 | 0.0099 | 0.0097 |
| `lightgbm` | 0.9900 | 0.9020 | 1.0000 | 0.9485 | 0.9980 | 0.9758 | 0.0110 | 0.0096 |
| `lightgbm_tabular_ablation` | 0.9870 | 0.8762 | 1.0000 | 0.9340 | 0.9978 | 0.9744 | 0.0143 | 0.0095 |
| `hybrid_graph_ml` | 0.9860 | 0.9239 | 0.9239 | 0.9239 | 0.9982 | 0.9793 | 0.0077 | 0.0106 |

Top Features (LightGBM Gain):
- `log_amount`: 1033.0
- `shared_ip_accounts`: 553.0
- `beneficiary_age`: 547.0
- `amount_vs_sender_avg`: 510.0
- `time_since_last_tx_hours`: 501.0
- `shared_device_accounts`: 355.0

## Task: `insurance_fraud` (Insurance)
- Split Sizes: Train=1560, Validation=520, Test=520
- Promotion Gate (>85% Acc, >=80% P/R/F1): **PASSED**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.9173 | 0.6807 | 0.9419 | 0.7902 | 0.9781 | 0.8856 | 0.0876 | 0.0724 |
| `logistic_regression` | 0.9981 | 1.0000 | 0.9884 | 0.9942 | 0.9995 | 0.9981 | 0.0000 | 0.0028 |
| `random_forest` | 0.9962 | 0.9884 | 0.9884 | 0.9884 | 0.9997 | 0.9985 | 0.0023 | 0.0091 |
| `xgboost` | 0.9942 | 0.9770 | 0.9884 | 0.9827 | 0.9997 | 0.9985 | 0.0046 | 0.0047 |
| `lightgbm` | 0.9942 | 0.9770 | 0.9884 | 0.9827 | 0.9993 | 0.9972 | 0.0046 | 0.0023 |
| `lightgbm_tabular_ablation` | 0.9769 | 0.8936 | 0.9767 | 0.9333 | 0.9954 | 0.9706 | 0.0230 | 0.0194 |
| `hybrid_graph_ml` | 0.9942 | 0.9770 | 0.9884 | 0.9827 | 0.9969 | 0.9933 | 0.0046 | 0.0046 |

Top Features (LightGBM Gain):
- `amount_vs_type_baseline`: 1138.0
- `days_policy_to_incident`: 876.0
- `log_claim_amount`: 616.0
- `agent_claim_volume`: 493.0
- `days_incident_to_submission`: 472.0
- `provider_claim_volume`: 332.0

## Task: `duplicate_claims` (Insurance)
- Split Sizes: Train=1560, Validation=520, Test=520
- Promotion Gate (>85% Acc, >=80% P/R/F1): **PASSED**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.9250 | 0.3968 | 0.9615 | 0.5618 | 0.9051 | 0.3875 | 0.0769 | 0.0485 |
| `logistic_regression` | 0.9981 | 1.0000 | 0.9615 | 0.9804 | 0.9975 | 0.9788 | 0.0000 | 0.0047 |
| `random_forest` | 0.9942 | 0.9259 | 0.9615 | 0.9434 | 0.9993 | 0.9901 | 0.0040 | 0.0063 |
| `xgboost` | 0.9904 | 0.8621 | 0.9615 | 0.9091 | 0.9995 | 0.9928 | 0.0081 | 0.0048 |
| `lightgbm` | 0.9962 | 0.9615 | 0.9615 | 0.9615 | 0.9991 | 0.9879 | 0.0020 | 0.0024 |
| `lightgbm_tabular_ablation` | 0.9962 | 0.9615 | 0.9615 | 0.9615 | 0.9995 | 0.9928 | 0.0020 | 0.0042 |
| `hybrid_graph_ml` | 0.9942 | 0.9259 | 0.9615 | 0.9434 | 0.9917 | 0.9691 | 0.0040 | 0.0048 |

Top Features (LightGBM Gain):
- `amount_vs_type_baseline`: 1054.0
- `days_policy_to_incident`: 918.0
- `log_claim_amount`: 750.0
- `agent_claim_volume`: 533.0
- `days_incident_to_submission`: 420.0
- `provider_claim_volume`: 418.0

## Task: `lending_anomaly` (Lending)
- Split Sizes: Train=1560, Validation=520, Test=520
- Promotion Gate (>85% Acc, >=80% P/R/F1): **PASSED**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | 0.9885 | 0.9423 | 1.0000 | 0.9703 | 0.9977 | 0.9854 | 0.0142 | 0.0315 |
| `logistic_regression` | 0.9808 | 0.9074 | 1.0000 | 0.9515 | 1.0000 | 1.0000 | 0.0237 | 0.0292 |
| `random_forest` | 0.9846 | 0.9500 | 0.9694 | 0.9596 | 0.9978 | 0.9868 | 0.0118 | 0.0205 |
| `xgboost` | 0.9846 | 0.9327 | 0.9898 | 0.9604 | 0.9959 | 0.9760 | 0.0166 | 0.0125 |
| `lightgbm` | 0.9942 | 0.9703 | 1.0000 | 0.9849 | 0.9994 | 0.9969 | 0.0071 | 0.0057 |
| `lightgbm_tabular_ablation` | 0.9250 | 0.7810 | 0.8367 | 0.8079 | 0.9791 | 0.9260 | 0.0545 | 0.0597 |
| `hybrid_graph_ml` | 0.9904 | 0.9515 | 1.0000 | 0.9751 | 0.9981 | 0.9878 | 0.0118 | 0.0068 |

Top Features (LightGBM Gain):
- `amount_to_income_limit_ratio`: 1429.0
- `log_requested_amount`: 1147.0
- `shared_device_applicants`: 716.0
- `introducer_volume`: 656.0
- `shared_bank_applicants`: 321.0
- `income_band_ordinal`: 140.0
