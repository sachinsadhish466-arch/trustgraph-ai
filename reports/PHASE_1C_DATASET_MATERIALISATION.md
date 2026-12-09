# TRUSTGRAPH AI — Phase 1C Dataset Materialisation Report

## 1. Change-Control Baseline
- **Git Branch**: `main`
- **Git Commit**: `eda7524b0b42e85b51ee73f45681fdc0466ffb45`
- **Generation Timestamp (UTC)**: `2026-12-09T08:36:28.508134+00:00`
- **Scope Compliance**:
  - Used unmodified Phase 1B generator implementations (`database/seed/generators.py`, `ml/evaluation/generator_and_validation_audit.py`) and unmodified Phase 1 joint-entity splitter (`ml/evaluation/entity_isolation.py`).
  - Zero ML models were trained or tuned; acceptance thresholds, API routes, frontend components, and historical Phase 1 reports remained untouched.
  - All frozen datasets (`data/synthetic/`) and partitions (`data/processed/`) reside under existing `.gitignore` data exclusions while versioned manifests and SHA-256 sums live in `data/manifests/`.

## 2. Frozen Source Datasets (`data/synthetic/`)

| Dataset | Version | Seed | Generator Function | File Path | File Size (Bytes) | Rows × Cols | Pos / Neg | Status |
|---|---|---:|---|---|---:|---:|---|---|
| **banking** | `v1` | 42 | `database.seed.generators.generate_banking_dataset(n_transactions=5000, seed=42)` | `data/synthetic/banking/banking_v1.parquet` | 164,626 | 5,000 × 15 | 800 / 4,200 | **PASS** |
| **insurance** | `v1` | 42 | `database.seed.generators.generate_insurance_claims_dataset(n_claims=2600, seed=42)` | `data/synthetic/insurance/insurance_v1.parquet` | 243,315 | 2,600 × 16 | 468 / 2,132 | **PASS** |
| **lending** | `v1` | 42 | `database.seed.generators.generate_lending_dataset(n_apps=2600, seed=42)` | `data/synthetic/lending/lending_v1.parquet` | 200,948 | 2,600 × 12 | 416 / 2,184 | **PASS** |
| **hard_banking** | `v1` | 101 | `ml.evaluation.generator_and_validation_audit.generate_hard_overlapping_banking(n_transactions=4000, seed=101)` | `data/synthetic/hard_banking/hard_banking_v1.parquet` | 138,180 | 4,000 × 15 | 640 / 3,360 | **PASS** |

## 3. Persisted Train, Validation, and Test Partitions (`data/processed/`)
Generated via `ml.evaluation.entity_isolation.split_by_joint_entity_components` (`split_seed=42`, `60/20/20` capacity targets, zero label usage during grouping):

| Dataset | Partition | File Path | File Size (Bytes) | Rows | Pos | Neg | Pos % |
|---|---|---|---:|---:|---:|---:|---:|
| **banking** | `train` | `data/processed/banking/train.parquet` | 101,593 | 2,977 | 535 | 2,442 | 17.97% |
| **banking** | `validation` | `data/processed/banking/validation.parquet` | 41,026 | 1,010 | 137 | 873 | 13.56% |
| **banking** | `test` | `data/processed/banking/test.parquet` | 40,643 | 1,013 | 128 | 885 | 12.64% |
| **insurance** | `train` | `data/processed/insurance/train.parquet` | 149,430 | 1,549 | 287 | 1,262 | 18.53% |
| **insurance** | `validation` | `data/processed/insurance/validation.parquet` | 57,886 | 525 | 97 | 428 | 18.48% |
| **insurance** | `test` | `data/processed/insurance/test.parquet` | 58,163 | 526 | 84 | 442 | 15.97% |
| **lending** | `train` | `data/processed/lending/train.parquet` | 124,287 | 1,560 | 247 | 1,313 | 15.83% |
| **lending** | `validation` | `data/processed/lending/validation.parquet` | 46,524 | 520 | 91 | 429 | 17.50% |
| **lending** | `test` | `data/processed/lending/test.parquet` | 46,842 | 520 | 78 | 442 | 15.00% |
| **hard_banking** | `train` | `data/processed/hard_banking/train.parquet` | 85,962 | 2,375 | 379 | 1,996 | 15.96% |
| **hard_banking** | `validation` | `data/processed/hard_banking/validation.parquet` | 35,792 | 813 | 139 | 674 | 17.10% |
| **hard_banking** | `test` | `data/processed/hard_banking/test.parquet` | 35,997 | 812 | 122 | 690 | 15.02% |

## 4. Manifest & Governance Artifacts Created
- `data/manifests/SHA256SUMS` (`16` SHA-256 digests: `4` source datasets + `12` split partitions)
- `data/manifests/dataset_manifest.json` (complete file paths, sizes, seeds, schemas, positive/negative counts, file & canonical content checksums)
- `data/manifests/split_manifest.json` (partition file paths, sizes, row counts, seeds, entity dimensions, component counts, class balance, overlap status)
- `reports/leakage_audit/phase1c_verification_summary.json` (machine-readable independent disk validation + reproducibility verification results)
- Immutability guard: `materialise_all(..., overwrite=False)` raises `FileExistsError` if any frozen Parquet file already exists, preventing accidental overwrite of `v1`.
