# TRUSTGRAPH AI — Phase 1C Independent Dataset Integrity Audit

All checks in this report were computed **independently by reloading the persisted Parquet files from `data/synthetic/` and `data/processed/`** (`ml/evaluation/dataset_materialisation.py::validate_persisted_dataset_from_disk`), never reusing in-memory Phase 1B results (`reports/leakage_audit/phase1c_verification_summary.json`).

## 1. Record Completeness, Schema, Nulls & Duplicate Audit

| Dataset | Reloaded Rows × Cols | Sum of Splits (`tr + va + te`) | Exact ID 1-to-1 Match | Duplicate Rows | Non-zero Null Columns | Status |
|---|---|---|---|---:|---|---|
| **banking** | 5,000 × 15 | 5,000 (`2977+1010+1013`) | `True` | 0 | `merchant_token: 3,735` (expected for non-merchant P2P/IMPS/NEFT) | **PASS** |
| **insurance** | 2,600 × 16 | 2,600 (`1549+525+526`) | `True` | 0 | None (all 16 columns `0` nulls) | **PASS** |
| **lending** | 2,600 × 12 | 2,600 (`1560+520+520`) | `True` | 0 | `introducer_token: 869` (expected direct digital applications) | **PASS** |
| **hard_banking** | 4,000 × 15 | 4,000 (`2375+813+812`) | `True` | 0 | `merchant_token: 4,000` (all null in `hard_banking` schema) | **PASS** |

## 2. Numeric Feature Distributions & Entity Uniqueness (Reloaded from Disk)

| Dataset | Feature | Min | Median | Mean | Max | Entity Uniqueness |
|---|---|---:|---:|---:|---:|---|
| **banking** | `amount` | 50.00 | 6,768.49 | 26,897.84 | 345,788.93 | `sender=618`, `receiver=519`, `device=251`, `ip=180`, `merchant=96` |
| **banking** | `beneficiary_age` | 0.00 | 176.00 | 230.85 | 719.00 | — |
| **insurance** | `claim_amount` | 13,064.75 | 95,388.76 | 153,248.01 | 1,386,835.05 | `claimant=762`, `policy=904`, `provider=110`, `agent=90`, `payment=647`, `doc_hashes=3,580` |
| **lending** | `requested_amount` | 20,322.10 | 199,790.18 | 347,489.39 | 2,899,209.59 | `applicant=1,166`, `device=864`, `bank=954`, `introducer=90`, `doc_hashes=3,783` |
| **hard_banking** | `amount` | 150.00 | 11,357.45 | 29,672.64 | 219,133.67 | `sender=790`, `receiver=636`, `device=595`, `ip=320` |
| **hard_banking** | `beneficiary_age` | 0.00 | 67.00 | 118.22 | 399.00 | — |

## 3. Independent Cross-Partition Entity Overlap Matrix (Reloaded Partitions)

Every primary isolation column, cross-role namespace, and auxiliary identifier/hash list column was recomputed directly from the 12 persisted partition files:

| Dataset | Components | Largest Comp | Split Violations | Primary Columns Overlap | Cross-Role Account Overlap | Secondary / Document Hash Overlap | Max Any Overlap |
|---|---:|---:|---:|---|---|---|---|
| **banking** | 30 | 240 | **0** | `sender=0`, `receiver=0`, `device=0`, `ip=0` | `_namespace_account_cross_role=0` | `merchant_token=0` | **0** |
| **insurance** | 25 | 152 | **0** | `claimant=0`, `provider=0`, `agent=0`, `payment=0` | N/A | `policy_token=0`, `supporting_document_hashes=0` | **0** |
| **lending** | 92 | 145 | **0** | `applicant=0`, `device=0`, `bank=0`, `introducer=0` | N/A | `document_hashes=0` | **0** |
| **hard_banking** | 25 | 230 | **0** | `sender=0`, `receiver=0`, `device=0`, `ip=0` | `_namespace_account_cross_role=0` | N/A | **0** |

## 4. Acceptance Audit Decision
All four persisted datasets and all twelve split files satisfy every integrity criterion (**0 duplicates, 0 split violations, 0 cross-partition entity overlaps, valid pos/neg balance in every partition**): **PASS**.
