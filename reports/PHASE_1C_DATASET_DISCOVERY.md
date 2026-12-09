# TRUSTGRAPH AI — Phase 1C Dataset Storage Discovery & Verification Report

## 1. Executive Summary & Classification
A read-only workspace inspection across `data/`, `datasets/`, `database/`, `reports/`, `artifacts/`, and `ml/` confirms that **none of the four synthetic datasets generated during Phase 1B (`Banking 5,000`, `Insurance 2,600`, `Lending 2,600`, `Hard Overlapping Banking 4,000`) were persisted to disk** as CSV, Parquet, JSONL, Pickle, or database records matching the Phase 1B generator version.

During Phase 1 and Phase 1B, the generator functions were invoked **strictly in memory** by `scripts/run_phase1_entity_isolation_audit.py` and `scripts/run_phase1b_diagnostics.py`, evaluated temporarily, and serialized only as aggregate summary statistics and diagnostic JSONs.

| Dataset (Target Phase 1B Spec) | Records Expected | Persistent Record File Found? | Data Availability | Generator Version Alignment | Classification |
|---|---:|---|---|---|---|
| **Banking** (`seed=42`) | 5,000 | No (`data/synthetic/` empty) | Summary statistics only (`phase1b_diagnostics.json`) | Summary stats reflect latest Phase 1B generator (`13:55:56`); raw rows not saved | **DIAGNOSTICS_ONLY** |
| **Insurance** (`seed=42`) | 2,600 | No (`data/synthetic/` empty) | Summary statistics only (`phase1b_diagnostics.json`) | Summary stats reflect latest Phase 1B generator (`13:55:56`); raw rows not saved | **DIAGNOSTICS_ONLY** |
| **Lending** (`seed=42`) | 2,600 | No (`data/synthetic/` empty) | Summary statistics only (`phase1b_diagnostics.json`) | Summary stats reflect latest Phase 1B generator (`13:55:56`); raw rows not saved | **DIAGNOSTICS_ONLY** |
| **Hard Overlapping Banking** (`seed=101`) | 4,000 | No (`data/synthetic/` empty) | Summary statistics only (`phase1b_diagnostics.json`) | Summary stats reflect latest Phase 1B generator (`13:55:56`); raw rows not saved | **DIAGNOSTICS_ONLY** |

*(Note on SQLite database `data/trustgraph.db`: contains older seeded/API test rows — `1,360` banking, `600` insurance, `600` lending — written at `09-12-2026 13:15:10` prior to Phase 1B using legacy global token prefixes such as `acct_0001`, `clm_cust_0001`, and `app_cust_0002`, rather than the Phase 1B reconstructed cohorts or target sizes.)*

---

## 2. Directory Inventory Results

| Directory Inspected | Exists? | Contents Observed | Relevance to Phase 1B Synthetic Datasets |
|---|---|---|---|
| `data/synthetic/` | Yes | **Empty (0 files, including hidden files)** | Intended destination for synthetic outputs; nothing saved |
| `data/processed/` | Yes | **Empty (0 files)** | No processed Phase 1B datasets or train/val/test splits stored |
| `data/interim/` | Yes | **Empty (0 files)** | No intermediate dataset outputs stored |
| `data/external_test/` | Yes | **Empty (0 files)** | Empty |
| `datasets/` | **No** | Directory does not exist | N/A |
| `artifacts/` (repo root) | **No** | Directory does not exist | N/A |
| `data/` (database files) | Yes | `data/trustgraph.db` (`2,375,680` bytes, `09-12-2026 13:15:10`); `data/mlflow.db` (`1,138,688` bytes, `09-12-2026 10:04:20`) | `trustgraph.db` holds pre-Phase-1B demo seed + readiness test rows (`1,360` bank, `600` ins, `600` loan), **not** Phase 1B `5k/2.6k/2.6k/4k` cohorts |
| `data/manifests/` | Yes | `data/manifests/datasets.json` (`23,345` bytes, `09-12-2026 10:03:05`) | Manifest for external datasets (`amlsim_source`, etc.), no entries for Phase 1B synthetic datasets |
| `data/raw/` | Yes | External datasets & generators: `amlsim/20K_*`, `amlsim_source/`, `insurance/generated/insurance_claims_100k.parquet` (`11,743,382` bytes, `09-12-2026 09:59:09`), `insurance/gnotheia/v1|v2/train.parquet`, `samples/free_insurance_100m/sample_2000.parquet`; empty dirs under `ibm_aml`, `ieee_cis`, `paysim`, `ulb_creditcard`, `lending/home_credit`, `lending/generated` | External benchmarks & old synthetic claims archive; **not** the 4 Phase 1B cohort datasets |
| `ml/artifacts/` | Yes | 5 `.joblib` model files (`10:03:48–10:04:20`) + `evaluation_summary.json` (`54,267` bytes, `09-12-2026 10:04:20`) | Pre-Phase-1B model binaries & evaluation metrics only |
| `database/` | Yes | Code/migrations/seeders (`database/seed/generators.py` `35,276` bytes @ `13:50:17`; `database/seed/seeder.py` `8,453` bytes @ `03-12-2026`) | Source code only; no stored dataset files |
| `reports/` | Yes | Markdown reports and summary JSONs under `reports/` and `reports/leakage_audit/` | Contains aggregate diagnostic JSONs only, no row-level datasets |

---

## 3. Target Dataset Verification Detail

### 3.1 Banking (`5,000` records, `seed=42`)
- **Exact File Path**: None (`NOT_FOUND` on disk as CSV/Parquet/JSON/Pickle). Summary recorded at `reports/leakage_audit/phase1b_diagnostics.json`.
- **Legacy DB Check (`data/trustgraph.db`, table `bank_transactions`)**: `2,375,680` bytes (SQLite DB), `1,360` rows (`MIN(sender_account_token) = 'acct_0001'`, `source IN ('api', 'seed')`), modified `09-12-2026 13:15:10` — **stale / pre-Phase-1B schema & subset** (`1,360 != 5,000` and pre-cohort naming vs `database/seed/generators.py` modified `09-12-2026 13:50:17`).
- **Actual Records vs Summary**: Only summary statistics exist (`phase1b_diagnostics.json`).
- **Latest Phase 1B Generator Alignment**: Generator code (`database/seed/generators.py`, `13:50:17`) and diagnostics (`13:55:56`) match; persistent raw records do not exist.
- **Status**: **`DIAGNOSTICS_ONLY`**

### 3.2 Insurance (`2,600` records, `seed=42`)
- **Exact File Path**: None (`NOT_FOUND` on disk; `data/raw/insurance/generated/insurance_claims_100k.parquet` is an earlier `11.74 MB` `09:59:09` 100k file, unrelated to the 2,600-record Phase 1B cohort benchmark). Summary recorded at `reports/leakage_audit/phase1b_diagnostics.json`.
- **Legacy DB Check (`data/trustgraph.db`, table `insurance_claims`)**: `600` rows (`'clm_cust_0001' .. 'clm_fcust_va_068'`), modified `09-12-2026 13:15:10` — **stale / pre-Phase-1B** (`600 != 2,600`).
- **Actual Records vs Summary**: Summary statistics only.
- **Latest Phase 1B Generator Alignment**: Diagnostics match (`13:55:56`); raw dataset not saved.
- **Status**: **`DIAGNOSTICS_ONLY`**

### 3.3 Lending (`2,600` records, `seed=42`)
- **Exact File Path**: None (`NOT_FOUND` on disk; `data/raw/lending/generated/` is empty). Summary recorded at `reports/leakage_audit/phase1b_diagnostics.json`.
- **Legacy DB Check (`data/trustgraph.db`, table `loan_applications`)**: `600` rows (`'app_cust_0002' .. 'app_fcust_va_058'`), modified `09-12-2026 13:15:10` — **stale / pre-Phase-1B** (`600 != 2,600`).
- **Actual Records vs Summary**: Summary statistics only.
- **Latest Phase 1B Generator Alignment**: Diagnostics match (`13:55:56`); raw dataset not saved.
- **Status**: **`DIAGNOSTICS_ONLY`**

### 3.4 Hard Overlapping Banking (`4,000` records, `seed=101`)
- **Exact File Path**: None (`NOT_FOUND` on disk). Defined dynamically in `ml/evaluation/generator_and_validation_audit.py` (`33,391` bytes, `09-12-2026 13:55:46`) and summarized in `reports/leakage_audit/phase1b_diagnostics.json`.
- **Actual Records vs Summary**: Summary statistics only (`phase1b_diagnostics.json`).
- **Latest Phase 1B Generator Alignment**: Diagnostics (`13:55:56`) were produced directly after the `13:55:46` edit to `ml/evaluation/generator_and_validation_audit.py`; raw dataset was not persisted.
- **Status**: **`DIAGNOSTICS_ONLY`**

---

## 4. Verification of Diagnostic Files

| Diagnostic File Path | Size (Bytes) | LastWriteTime | Contents | Source Data Referenced |
|---|---:|---|---|---|
| `reports/leakage_audit/phase1b_before_topology.json` | 4,896 | `09-12-2026 13:45:41` | Component counts, ablation sizes, entity counts only | **Temporary in-memory DataFrames** generated from pre-Phase-1B generators (`5000`, `2600`, `2600`, `4000`) |
| `reports/leakage_audit/phase1b_diagnostics.json` | 41,111 | `09-12-2026 13:55:56` | Generator seeds, before/after topology stats, isolation overlap matrices, class distributions, entity reuse, univariate ROC-AUC & feature quantiles, provenance metadata | **Temporary in-memory DataFrames** generated inside `scripts/run_phase1b_diagnostics.py` using the Phase 1B generators (`database/seed/generators.py` @ `13:50:17` and `ml/evaluation/generator_and_validation_audit.py` @ `13:55:46`) |
| `reports/ENTITY_SPLIT_OVERLAP_MATRIX.json` | 12,160 | `09-12-2026 13:39:58` | Cross-partition entity overlap matrices only (pre-Phase-1B) | **Temporary in-memory DataFrames** created inside `scripts/run_phase1_entity_isolation_audit.py` (`13:39:36`) prior to Phase 1B reconstruction |
| `reports/ENTITY_SPLIT_SAMPLE_DISTRIBUTION.json` | 5,948 | `09-12-2026 13:39:58` | Partition row & fraud/legit class distributions only (pre-Phase-1B) | **Temporary in-memory DataFrames** created inside `scripts/run_phase1_entity_isolation_audit.py` (`13:39:36`) prior to Phase 1B reconstruction |

None of the four diagnostic files contain raw transaction, claim, or loan records, nor do they point to saved Parquet/CSV paths on disk.

---

## 5. Reproducibility Assessment

### What IS Recorded
- **Deterministic Random Seeds**: Recorded in `reports/leakage_audit/phase1b_diagnostics.json` (`"generator_seeds": {"banking": 42, "insurance": 42, "lending": 42, "hard_overlapping_banking": 101}`), `reports/PHASE_1B_SYNTHETIC_DATA_QUALITY.md`, and `scripts/run_phase1b_diagnostics.py`.
- **Cohort Architecture & Parameters**: Implemented deterministically inside `database/seed/generators.py` (`30` Banking cohorts, `25` Insurance cohorts, `25` Lending cohorts) and `ml/evaluation/generator_and_validation_audit.py` (`25` Hard Banking cohorts) and verified deterministic in `tests/unit/test_phase1b_synthetic_topology.py::test_1_reproducible_population_generation`.
- **Execution Command**: Recorded in `reports/PHASE_1B_FINAL_SUMMARY.md`: `.\.venv\Scripts\python.exe scripts\run_phase1b_diagnostics.py`.

### Missing Files or Configuration
1. **No Saved Raw or Split Dataset Artifacts**: `data/synthetic/` and `data/processed/` contain `0` files. Neither full generated DataFrames nor frozen `train/val/test` component-isolated splits are persisted on disk.
2. **No Export / Serialization Script**: No script currently exports the deterministic Phase 1B DataFrames and their Phase 1 `split_by_joint_entity_components` partitions to Parquet/CSV with SHA-256 checksums.
3. **No Synthetic Dataset Manifest Entries**: `data/manifests/datasets.json` covers external datasets (`amlsim_source`, etc.) but contains zero entries or SHA-256 checksums for the reconstructed Phase 1B synthetic datasets.
4. **Function Signature Default Mismatch Note**: `generate_insurance_claims_dataset(n_claims=2400, seed=42)` and `generate_lending_dataset(n_apps=2400, seed=42)` default to `2,400` in `database/seed/generators.py`, whereas Phase 1 and Phase 1B diagnostics explicitly call `n_claims=2600` and `n_apps=2600`. Any future export script must pass explicit sizes (`5000`, `2600`, `2600`, `4000`) rather than relying on defaults.
5. **Stale Demo SQLite Seed**: `data/trustgraph.db` (`09-12-2026 13:15:10`) predates Phase 1B (`13:50:17` / `13:55:46`) and has not been re-seeded (nor should Phase 1C alter it unless separately requested).

---

## 6. Recommended Next Action
Before starting Phase 2 model retraining or evaluation:
1. Create a dedicated deterministic **dataset export & freeze script** (e.g., `scripts/export_phase1b_datasets.py`) that materializes the full Phase 1B datasets (`banking_5000.parquet`, `insurance_2600.parquet`, `lending_2600.parquet`, `hard_overlapping_banking_4000.parquet`) into `data/synthetic/` and their verified `train`/`val`/`test` joint-component splits into `data/processed/`.
2. Compute and record **SHA-256 checksums, exact row/column counts, seeds, and generator version metadata** in a manifest (`data/manifests/synthetic_datasets.json`) so all downstream Phase 2 training/evaluation runs consume immutable, checksum-verified artifacts from disk rather than regenerating transient in-memory DataFrames.
