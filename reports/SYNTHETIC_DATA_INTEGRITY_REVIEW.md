# Synthetic Data Integrity — Independent Audit & Controlled Ablations

**Review Date:** 2026-12-09  
**Scope:** `database/seed/generators.py` (`generate_banking_dataset`, `generate_insurance_claims_dataset`, `generate_lending_dataset`) and `ml/evaluation/generator_and_validation_audit.py` (`generate_hard_overlapping_banking`)

---

## 1. Label & Feature Separation Audit
- **Direct ID/Pattern Exclusion:** Verified string pool prefixes (`acct_mule_*`, `prov_coll_*`, `app_fcust_*`, `fraud_pattern`, `anomaly_pattern`) are never consumed by feature extractors ([banking.py](file:///d:/Banking_project/ml/features/banking.py), [insurance.py](file:///d:/Banking_project/ml/features/insurance.py), [lending.py](file:///d:/Banking_project/ml/features/lending.py)).
- **Disjoint Fraud Pools Across Chronological Splits:** Chronological `60/20/20` splits (`audit_fraud_entity_overlap`) achieve **`0` fraud-entity overlap** across all 12 audited entity columns (`sender`, `receiver`, `device`, `ip`, `claimant`, `provider`, `agent`, `payment_account`, `applicant`, `bank_account`, `introducer`), while benign everyday entities realistically recur (`410–448` legit accounts across 60 days).

---

## 2. Controlled Tests A–F on Banking (`N=5,000` Standard vs `N=4,000` Hard Benchmark)

| Controlled Test | Features / Dataset Scope | Accuracy | F1-Score | ROC-AUC | Promotion Gate |
|---|---|---:|---:|---:|---|
| **A. All Eligible Causal** | Full 20 causal + graph features (`generators.py`) | `0.9950` | `0.9848` | `0.9969` | **PASS** |
| **B. No Age/Dormant/Night Proxies** | Drops `beneficiary_age`, `is_new_beneficiary`, `is_dormant_reactivation`, `is_night_hour` | `0.9940` | `0.9817` | `0.9952` | **PASS** |
| **C. No Graph Features** | Drops all 5 graph/shared-identifier counts | `0.9950` | `0.9847` | `0.9948` | **PASS** |
| **D. Single-Event Intake Only** | ONLY `log_amount`, `is_night_hour`, `beneficiary_age`, `is_new_beneficiary`, `is_upi_or_imps` | **`0.9940`** | **`0.9817`** | **`0.9934`** | **PASS** |
| **E. Difficult Overlapping Benchmark** | `generate_hard_overlapping_banking` (`Test N=800`, `0` fraud overlap) | `0.9213` | `0.6897` | `0.9508` | **BLOCKED** |
| **F. Unseen Typology (`dormant`)** | Zero-shot `dormant_reactivation` holdout | `0.9587` | `0.0000` | `0.9999` | **BLOCKED** |

---

## 3. Critical Integrity Finding: Unrealistic Separability in Standard Banking Generator
- Controlled Test **D** proves that **`98.17%` F1 is achievable using ONLY 5 single-transaction fields with zero sequence history and zero graph features** on `generate_banking_dataset`!
- **Why?** Legitimate UPI payments (`81%` of legit volume) center near `exp(7.2) ~ Rs 1,339`, with `82%` aged beneficiaries (`15–720` days), whereas fraud generators emit `Rs 12,000–195,000` transfers to `0–5` day beneficiaries. Consequently:
  1. Standalone `log_amount` yields **`0.9853` univariate ROC-AUC** and `beneficiary_age` yields **`0.9606`**.
  2. Standard `generators.py` benchmarks confirm pipeline plumbing & causal code paths, **but significantly overstate real-world fraud separability** compared to real bank distributions.
- By contrast, `generate_hard_overlapping_banking` (Test **E**: 25% legit hub merchants, 22% shared corporate devices, lognormal overlapping amounts, aged stealth fraud) drops LightGBM to `68.97%` F1 (`Hybrid = 71.79%`, **BLOCKED**), providing a far more realistic upper-bound stress test.
- Similarly, in Insurance (`univariate ROC-AUC: shared_payment_claimants = 0.9872`, `days_policy_to_incident = 0.9005`) and Lending (`shared_bank_applicants = 0.9710`, `shared_device_applicants = 0.9575`), synthetic ring structures are cleaner than noisy institutional production logs.
