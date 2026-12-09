# TRUSTGRAPH AI — Phase 1B Synthetic Data Quality, Overlap & Provenance Audit

## 1. Generator Configurations & Deterministic Seeds
- `database/seed/generators.py`:
  - `generate_banking_dataset(n_transactions=5000, seed=42)` — 30 independent cohorts (`18` train, `6` val, `6` test time windows; 40% `pure_legit`, 40% `mixed`, 20% `fraud_ring`).
  - `generate_insurance_claims_dataset(n_claims=2600, seed=42)` — 25 cohorts (`15` train, `5` val, `5` test).
  - `generate_lending_dataset(n_apps=2600, seed=42)` — 25 cohorts (`15` train, `5` val, `5` test).
- `ml/evaluation/generator_and_validation_audit.py`:
  - `generate_hard_overlapping_banking(n_transactions=4000, seed=101)` — 25 cohorts (`15` train, `5` val, `5` test).

## 2. Fraud Scenario & Class Balance Preservation

| Domain | Total | Positive Count | Positive % | Negative Count | Scenario Distribution |
|---|---:|---:|---:|---:|---|
| **Banking** | 5,000 | 800 | 16.00% | 4,200 | `legitimate`: 4,200, `money_mule_fan_in_out`: 340, `velocity_burst`: 270, `circular_layering`: 111, `shared_device_ring`: 50, `dormant_reactivation`: 29 |
| **Insurance** | 2,600 | 468 | 18.00% | 2,132 | `legitimate`: 2,132, `duplicate_doc_hash`: 125, `provider_agent_collusion`: 122, `shared_payment_cluster`: 120, `suspiciously_early_claim`: 101 |
| **Lending** | 2,600 | 416 | 16.00% | 2,184 | `normal`: 2,184, `repeated_application`: 176, `introducer_ring`: 81, `identity_account_mismatch`: 80, `doc_reuse`: 79 |
| **Hard Banking** | 4,000 | 640 | 16.00% | 3,360 | `legitimate_overlap`: 3,360, `stealth_overlap_fraud`: 640 |

## 3. Feature Distribution Overlap & Single-Feature Separability Check
To ensure labels cannot be trivially decoded from a single synthetic proxy feature, univariate ROC-AUC and `P10..P90` interval IoU (`p10_p90_iou`) were measured across every numeric & degree attribute (`reports/leakage_audit/phase1b_diagnostics.json`):

### 3.1 Banking (`max_univariate_roc_auc = 0.8418`)
| Feature | Univariate ROC-AUC | P10–P90 IoU | Legit Median (P10 – P90) | Fraud Median (P10 – P90) |
|---|---:|---:|---|---|
| `amount` (INR) | 0.8166 | 0.5210 | 4,900.23 (767.01 – 61,030.88) | 46,368.07 (6,816.21 – 104,828.47) |
| `beneficiary_age` (days) | 0.8418 | 0.2496 | 242.0 (4.0 – 610.0) | 4.0 (1.0 – 156.0) |
| `sender_tx_degree` | 0.7507 | 0.5714 | 11.0 (7.0 – 16.0) | 6.0 (2.0 – 15.0) |
| `receiver_tx_degree` | 0.5747 | 0.6667 | 10.0 (6.0 – 29.0) | 14.0 (5.0 – 22.0) |

- **Hardness Checks**: `482` (`11.48%`) legitimate transactions `>= Rs 50,000`, `142` (`17.75%`) fraud probes `<= Rs 12,000`, `756` legitimate transfers to new beneficiaries `<= 7` days, and `227` fraud transfers to aged beneficiaries `>= 30` days.

### 3.2 Insurance (`max_univariate_roc_auc = 0.6863`)
| Feature | Univariate ROC-AUC | P10–P90 IoU | Legit Median (P10 – P90) | Fraud Median (P10 – P90) |
|---|---:|---:|---|---|
| `claim_amount` (INR) | 0.6705 | 0.8795 | 85,641.71 (35,490.93 – 344,650.19) | 141,389.42 (68,635.37 – 340,545.59) |
| `policy_to_incident_days` | 0.6863 | 0.5996 | 431.5 (61.1 – 803.0) | 258.0 (6.0 – 539.0) |
| `incident_to_submit_days` | 0.6829 | 0.5727 | 7.0 (2.0 – 12.0) | 4.0 (1.0 – 8.3) |

- **Hardness Checks**: `258` legitimate high claims `>= Rs 300,000`, `244` modest fraud claims `<= Rs 150,000`, `155` legitimate early claims `<= 30` days after policy start, and `337` seasoned-policy fraud claims `>= 90` days.

### 3.3 Lending (`max_univariate_roc_auc = 0.8192`)
| Feature | Univariate ROC-AUC | P10–P90 IoU | Legit Median (P10 – P90) | Fraud Median (P10 – P90) |
|---|---:|---:|---|---|
| `requested_amount` (INR) | 0.6970 | 0.4721 | 181,182.49 (53,294.82 – 728,962.76) | 390,866.48 (109,444.15 – 1,365,560.10) |
| `introducer_degree` | 0.8192 | 0.5417 | 24.0 (17.0 – 33.0) | 13.0 (9.0 – 30.0) |
| `device_degree` | **0.5066** | **0.8000** | 4.0 (1.0 – 11.0) | 4.0 (2.0 – 10.0) |

- **Hardness Checks**: `163` legitimate high-value applications `>= Rs 800,000`, `191` modest anomaly applications `<= Rs 350,000`, `1,920` legitimate applications using shared household/branch devices (`degree >= 2`), and `90` anomalous applications on low-degree devices (`<= 2`).

### 3.4 Hard Overlapping Banking (`max_univariate_roc_auc = 0.7698`)
| Feature | Univariate ROC-AUC | P10–P90 IoU | Legit Median (P10 – P90) | Fraud Median (P10 – P90) |
|---|---:|---:|---|---|
| `amount` (INR) | 0.5105 | 0.3592 | 11,333.76 (2,196.68 – 105,725.72) | 11,391.27 (3,325.16 – 40,511.61) |
| `beneficiary_age` (days) | 0.7698 | 0.2708 | 103.0 (4.0 – 336.0) | 5.0 (0.0 – 95.0) |
| `sender_tx_degree` | 0.7416 | 0.3750 | 6.0 (4.0 – 10.0) | 4.0 (2.0 – 7.0) |
| `receiver_tx_degree` | 0.7600 | 0.6842 | 7.0 (3.0 – 20.0) | 15.0 (7.0 – 22.0) |

- **Hardness Checks**: `621` (`18.48%`) legitimate transfers `>= Rs 50,000`, `335` (`52.34%`) stealth fraud probes `<= Rs 12,000`, `627` legitimate new-beneficiary payments `<= 7` days, and `215` stealth fraud transfers to aged beneficiaries `>= 30` days.

## 4. Feature Provenance & Governance Compliance
Verified programmatically across all 4 generators (`forbidden_fields_present == []`):
- Zero investigation-derived fields (`suspicious_documents`, `inconsistent_statements`, `identity_verified`, `approved_amount`, `payout_amount`, `fraud_risk_score`).
- Zero protected personal attributes (`gender`, `race`, `religion`, `caste`, `marital_status`, `nationality`, `ethnicity`).
- Full field provenance mapping recorded in `reports/leakage_audit/phase1b_diagnostics.json` (`feature_provenance`), distinguishing `pre_decision` payload attributes, `entity_id_graph_only` identifiers, `temporal_index` timestamps, `simulation_metadata` (`fraud_pattern` / `anomaly_pattern`, strictly excluded from feature matrices), and `post_investigation_target` ground-truth labels (`is_fraud_label`, `is_anomaly_label`).
