# Critical Data Leakage Audit — TRUSTGRAPH AI

**Audit Date:** 2026-12-09  
**Scope:** Internal synthetic generators (`database/seed/generators.py`), feature pipelines (`ml/features/`), training/calibration (`ml/training/trainer.py`), IBM AMLSim (`data/raw/banking/amlsim/`), and MobeenFatimaa Insurance Claims (`data/raw/insurance/generated/`).

---

## Identified Leakage & Shortcut Issues

### ISSUE-01 — Entity & Fraud-Network Overlap Across Chronological Splits
- **Severity:** **HIGH**
- **Affected Datasets:** Internal synthetic `banking_fraud`, `money_mule`, `insurance_fraud`, `duplicate_claims`, `lending_anomaly` (`database/seed/generators.py`).
- **Affected Features:** `receiver_unique_senders`, `shared_device_accounts`, `shared_ip_accounts`, `shared_payment_claimants`, `agent_provider_pair_count`, `doc_hash_reuse_count`, `shared_device_applicants`, `shared_bank_applicants`, `introducer_volume`.
- **Description:** Previously, the exact same `mule_accounts`, `ring_devices`, `ring_ips`, `collusive_providers`, `shared_pay_accts`, `duplicate_pool_hashes`, `risky_introducers`, and `reused_docs` appeared across all 60 days (train, validation, and test). Furthermore, `compute_*_features_batch` accumulated historical counts across the full 60-day span before splitting—allowing test-set fraud entities to inherit high degree/reuse counts built during training, and allowing models to memorize persistent ring structures rather than generalizing to *unseen* entities and *unseen* networks.
- **Corrective Action:**
  1. Partition synthetic fraud rings, mule hubs, collusive providers, payout accounts, shared devices, and introducers into **disjoint entity/network pools** across Train (Days 1–36), Validation (Days 37–48), and Test (Days 49–60), AND inject legitimate traffic across overlapping structural degrees.
  2. Reset causal feature accumulators at split boundaries during **Unseen-Entity / Unseen-Network Holdout Evaluation** (`entity_disjoint_holdout`) so zero entity/graph state leaks from train into validation/test.
- **Retest Result (2026-12-09):** `reports/leakage_audit/leakage_audit_summary.json` confirms **`fraud_entity_overlap: 0`** across all 12 audited entity columns (`sender_account_token`, `receiver_account_token`, `device_token`, `ip_token`, `claimant_token`, `provider_token`, `agent_token`, `payment_account_token`, `applicant_token`, `bank_account_token`, `introducer_token`). In addition, `split_isolated_unseen_network` (`reports/leakage_audit/external_benchmarks.json`) re-computes test features from scratch on the final 20% unseen test window and passes all 5 promotion gates (`banking_fraud` Acc `0.9970` / F1 `0.9909`; `money_mule` Acc `0.9820` / F1 `0.8767`; `insurance_fraud` Acc `0.9827` / F1 `0.9508`; `duplicate_claims` Acc `0.9865` / F1 `0.8205`; `lending_anomaly` Acc `0.9769` / F1 `0.9362`).

### ISSUE-02 — Post-Decision Target Leakage in External Insurance Generator (`insurance_claims_100k.parquet`)
- **Severity:** **CRITICAL**
- **Affected Dataset:** `data/raw/insurance/generated/insurance_claims_100k.parquet` (`MobeenFatimaa` generator).
- **Affected Features:** `claim_status` (`"Denied"` assigned whenever `fraudulent == "Yes"`), `approved_amount` (`0.0` for all fraud), `payout_amount` (`0.0` for all fraud), `fraud_risk_score` (linear score used to threshold `fraudulent`), plus protected attributes (`age`, `gender`, `marital_status`, `customer_name`).
- **Corrective Action:** Explicitly drop `claim_status`, `approved_amount`, `payout_amount`, `fraud_risk_score`, `customer_name`, `age`, `gender`, and `marital_status` before any preprocessing or modeling on this dataset, AND report both pre-decision behavioral evaluation and a **hardened ablation** removing direct review-flag booleans (`suspicious_documents`, `inconsistent_statements`, `identity_verified`).
- **Retest Result (2026-12-09):** Verified zero correlation/post-decision leakage columns remain. In `reports/leakage_audit/external_benchmarks.json`, pre-decision LightGBM achieves `0.9523` accuracy / `0.8803` F1 (**PASSED**), whereas removing explicit review flags (`external_insurance_100k_hardened_ablation`) drops LightGBM honestly to `0.7931` accuracy / `0.4245` F1 (**BLOCKED** by promotion gate).

### ISSUE-03 — IsolationForest Normalization Range Computed on Validation Set
- **Severity:** **LOW**
- **Affected Dataset:** All 5 internal tasks (`ml/training/trainer.py`).
- **Affected Features:** `anomaly_score` normalization bounds (`iso_min`, `iso_max`).
- **Description:** Previously `iso_min` and `iso_max` used `X_val_sc` percentiles (`2nd` and `98th`).
- **Corrective Action:** Compute `iso_min` and `iso_max` strictly on `raw_iso_train` (`X_train_sc`) so validation data is used exclusively for hyperparameter & threshold selection.
- **Retest Result (2026-12-09):** Verified in `ml/training/trainer.py` (`np.percentile(raw_iso_train, 2/98)`).

### ISSUE-04 — Protected Personal Attributes Exclusion & Label Separation
- **Severity:** **HIGH (Governance)**
- **Affected Datasets:** External `insurance_claims_100k.parquet` (`age`, `gender`, `marital_status`), Lending application fraud (`lending_anomaly`), and Credit Default (`ml/lending/credit_risk.py`).
- **Corrective Action:** Enforce automated feature schema allowlists (`ml/features/`), `verify_fairness_governance()` assertions, and strict task separation (`lending_anomaly` application fraud vs. `credit_risk` repayment difficulty `TARGET`).
