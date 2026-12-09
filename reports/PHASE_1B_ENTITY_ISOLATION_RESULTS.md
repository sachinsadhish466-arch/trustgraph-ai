# TRUSTGRAPH AI — Phase 1B Strict Joint Entity Isolation Revalidation Results

## 1. Purpose
After reconstructing all synthetic dataset generators using independent cohort topologies, the **unmodified Phase 1 strict joint-entity isolation algorithm** (`ml/evaluation/entity_isolation.py::split_by_joint_entity_components`) and chronological leakage audit (`scripts/run_leakage_audit.py`) were re-executed across all four datasets (`reports/leakage_audit/phase1b_diagnostics.json`).

**Strict Governance Verification**:
- Zero-overlap tolerance (`max_cross_partition_overlap == 0`) kept unchanged.
- Connected-component preservation (`component_split_violations == 0`) kept unchanged.
- Phase 1 historical reports (`reports/JOINT_ENTITY_ISOLATION_REMEDIATION.md`, `reports/ENTITY_SPLIT_OVERLAP_MATRIX.json`, `reports/ENTITY_SPLIT_SAMPLE_DISTRIBUTION.json`, `reports/PHASE_1_VALIDATION_INTEGRITY_SUMMARY.md`) preserved untouched.

## 2. Revalidation Outcome Summary

| Dataset | Total Rows | Components | Largest Component | Max Overlap | Component Split Violations | Chronological Fraud Overlap | Partition Viability | Final Decision |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **Banking** (`seed=42`) | 5,000 | 30 | 240 (4.80%) | **0** | **0** | **0** | Viable (all 3 splits) | **PASS** |
| **Insurance** (`seed=42`) | 2,600 | 25 | 152 (5.85%) | **0** | **0** | **0** | Viable (all 3 splits) | **PASS** |
| **Lending** (`seed=42`) | 2,600 | 92 | 145 (5.58%) | **0** | **0** | **0** | Viable (all 3 splits) | **PASS** |
| **Hard Overlapping Banking** (`seed=101`) | 4,000 | 25 | 230 (5.75%) | **0** | **0** | N/A | Viable (all 3 splits) | **PASS** |

## 3. Complete Cross-Partition Entity Overlap Matrix (After Phase 1B)

Every primary entity dimension, cross-role namespace, and auxiliary entity column was verified independently across `train`, `val`, and `test`:

### 3.1 Banking (`5,000` transactions)
- Enforced Joint Dimensions: `sender_account_token=0`, `receiver_account_token=0`, `device_token=0`, `ip_token=0`, `_namespace_account_cross_role=0` (`train_val`, `train_test`, `val_test` all `0`).
- Auxiliary Column Audit: `merchant_token=0` across all partition pairs.

### 3.2 Insurance (`2,600` claims)
- Enforced Joint Dimensions: `claimant_token=0`, `provider_token=0`, `agent_token=0`, `payment_account_token=0` (`train_val`, `train_test`, `val_test` all `0`).
- Auxiliary Column Audit: `policy_token=0`, `supporting_document_hashes=0` across all partition pairs.

### 3.3 Lending (`2,600` applications)
- Enforced Joint Dimensions: `applicant_token=0`, `device_token=0`, `bank_account_token=0`, `introducer_token=0` (`train_val`, `train_test`, `val_test` all `0`).
- Auxiliary Column Audit: `document_hashes=0` across all partition pairs.

### 3.4 Hard Overlapping Banking (`4,000` transactions)
- Enforced Joint Dimensions: `sender_account_token=0`, `receiver_account_token=0`, `device_token=0`, `ip_token=0`, `_namespace_account_cross_role=0` (`train_val`, `train_test`, `val_test` all `0`).

## 4. Partition Sample & Class Distributions (After Phase 1B)

| Dataset | Partition | Total Rows | Fraud / Anomaly Pos | Legitimate Neg | Positive Rate | Status |
|---|---|---:|---:|---:|---:|---|
| **Banking** | `train` | 2,977 | 535 | 2,442 | 17.97% | PASS |
| **Banking** | `val` | 1,010 | 137 | 873 | 13.56% | PASS |
| **Banking** | `test` | 1,013 | 128 | 885 | 12.64% | PASS |
| **Insurance** | `train` | 1,549 | 287 | 1,262 | 18.53% | PASS |
| **Insurance** | `val` | 525 | 97 | 428 | 18.48% | PASS |
| **Insurance** | `test` | 526 | 84 | 442 | 15.97% | PASS |
| **Lending** | `train` | 1,560 | 247 | 1,313 | 15.83% | PASS |
| **Lending** | `val` | 520 | 91 | 429 | 17.50% | PASS |
| **Lending** | `test` | 520 | 78 | 442 | 15.00% | PASS |
| **Hard Overlapping Banking** | `train` | 2,375 | 379 | 1,996 | 15.96% | PASS |
| **Hard Overlapping Banking** | `val` | 813 | 139 | 674 | 17.10% | PASS |
| **Hard Overlapping Banking** | `test` | 812 | 122 | 690 | 15.02% | PASS |

## 5. Distinction Between Validation Regimes
- **Entity Isolation**: Partition assignments (`split_by_joint_entity_components`) ensure no primary entity (`sender`, `receiver`, `device`, `ip`, `claimant`, `provider`, `agent`, `payment`, `applicant`, `bank_account`, `introducer`) or connected component spans train/val/test.
- **Network Isolation**: Disjoint cohort populations guarantee unseen network neighborhoods at evaluation time, with `0` cross-partition entity tokens even across shared role namespaces (`sender` vs. `receiver`).
- **Temporal Isolation**: Chronological 60%/20%/20% evaluation (`scripts/run_leakage_audit.py`) yields `0` cross-period fraud-entity overlap across Banking (`sender`, `receiver`, `device`, `ip`), Insurance (`claimant`, `provider`, `agent`, `payment`), and Lending (`applicant`, `device`, `bank`, `introducer`).
- **Scenario Isolation**: Pattern-specific labels (`fraud_pattern` / `anomaly_pattern`) stay metadata-only and excluded from features, supporting per-scenario recall slicing in Phase 2 without leakage.

## 6. Chronological Leakage Regression Check (`60/20/20`)
Verified `fraud_entity_overlap = 0` across every audited column (`reports/leakage_audit/phase1b_diagnostics.json`):
- **Banking**: `sender_account_token=0`, `receiver_account_token=0`, `device_token=0`, `ip_token=0`
- **Insurance**: `claimant_token=0`, `provider_token=0`, `agent_token=0`, `payment_account_token=0`
- **Lending**: `applicant_token=0`, `device_token=0`, `bank_account_token=0`, `introducer_token=0`

