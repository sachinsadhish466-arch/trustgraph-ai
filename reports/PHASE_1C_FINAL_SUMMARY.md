# TRUSTGRAPH AI — Phase 1C Final Summary & Acceptance Decision

## 1. Git Baseline & Change-Control Compliance
- **Branch**: `main`
- **Commit**: `eda7524b0b42e85b51ee73f45681fdc0466ffb45`
- **Change-Control Integrity**:
  - Zero ML models trained or tuned; zero model architectures, acceptance thresholds, API routes, frontend components, or historical Phase 1 reports modified.
  - All frozen datasets (`data/synthetic/`) and derived splits (`data/processed/`) reside strictly in `.gitignore`-covered locations; versioned metadata manifests and checksums reside in `data/manifests/`.

## 2. Final Acceptance Matrix

| Dataset | Frozen Source Path | Split Partitions (`tr / va / te`) | Source Rows | Split Sum & 1-to-1 IDs | Max Entity Overlap | Split Violations | SHA-256 Verified | Reproducible (`tmp_dir`) | Phase 1C Decision |
|---|---|---|---:|---|---|---|---|---|---|
| **banking** (`seed=42`) | `data/synthetic/banking/banking_v1.parquet` | `2977 / 1010 / 1013` | 5,000 | `5,000` (`True`) | **0** | **0** | `True` (4/4 files) | `True` (exact bytes & canonical) | **PASS** |
| **insurance** (`seed=42`) | `data/synthetic/insurance/insurance_v1.parquet` | `1549 / 525 / 526` | 2,600 | `2,600` (`True`) | **0** | **0** | `True` (4/4 files) | `True` (exact bytes & canonical) | **PASS** |
| **lending** (`seed=42`) | `data/synthetic/lending/lending_v1.parquet` | `1560 / 520 / 520` | 2,600 | `2,600` (`True`) | **0** | **0** | `True` (4/4 files) | `True` (exact bytes & canonical) | **PASS** |
| **hard_banking** (`seed=101`) | `data/synthetic/hard_banking/hard_banking_v1.parquet` | `2375 / 813 / 812` | 4,000 | `4,000` (`True`) | **0** | **0** | `True` (4/4 files) | `True` (exact bytes & canonical) | **PASS** |

## 3. Commands Executed & Observed Outcomes
1. `.\.venv\Scripts\python.exe scripts\materialise_phase1c_datasets.py` — Exit `0`:
   - Materialised 4 frozen Parquet datasets (`5,000`, `2,600`, `2,600`, `4,000`) and 12 partition Parquet files (`train`, `validation`, `test`).
   - Generated `data/manifests/SHA256SUMS` (`16` entries), `data/manifests/dataset_manifest.json`, `data/manifests/split_manifest.json`, and `reports/leakage_audit/phase1c_verification_summary.json`.
   - Verified 16/16 SHA-256 checksums, zero duplicate rows, zero cross-partition entity overlaps, zero component split violations, balanced positive/negative counts across all 12 partitions, and 4/4 exact temporary-directory Parquet regeneration matches.
2. `.\.venv\Scripts\python.exe -m pytest tests/unit/test_phase1c_dataset_materialisation.py -v` — **`6 passed in 6.65s`**.
3. `.\.venv\Scripts\python.exe -m pytest -v` (full repository suite) — **`50 passed, 0 failed, 40 warnings in 56.66s`**.

## 4. Files Added in Phase 1C (Zero Modified Existing Code)
- **Code & Runner**:
  - `ml/evaluation/dataset_materialisation.py`
  - `scripts/materialise_phase1c_datasets.py`
  - `tests/unit/test_phase1c_dataset_materialisation.py`
- **Frozen Datasets (`.gitignore`-protected)**:
  - `data/synthetic/banking/banking_v1.parquet`
  - `data/synthetic/insurance/insurance_v1.parquet`
  - `data/synthetic/lending/lending_v1.parquet`
  - `data/synthetic/hard_banking/hard_banking_v1.parquet`
- **Derived Partitions (`.gitignore`-protected)**:
  - `data/processed/{banking,insurance,lending,hard_banking}/{train,validation,test}.parquet` (`12` files)
- **Manifests & Checksums**:
  - `data/manifests/SHA256SUMS`
  - `data/manifests/dataset_manifest.json`
  - `data/manifests/split_manifest.json`
  - `reports/leakage_audit/phase1c_verification_summary.json`
- **Reports**:
  - `reports/PHASE_1C_DATASET_MATERIALISATION.md`
  - `reports/PHASE_1C_DATASET_INTEGRITY_AUDIT.md`
  - `reports/PHASE_1C_REPRODUCIBILITY_REPORT.md`
  - `reports/PHASE_1C_FINAL_SUMMARY.md`

## 5. Remaining Limitations & Readiness for Phase 2
- Frozen synthetic benchmarks are deterministic closed-world datasets designed to validate pipeline and topological integrity cleanly; open-world external benchmark testing (IBM AMLSim, IEEE-CIS, PaySim, ULB) remains essential in Phase 2 alongside these frozen cohorts.
- Pre-existing `.joblib` artifacts in `ml/artifacts/` and legacy demo rows in `data/trustgraph.db` remain historical snapshots from prior phases and have not yet been retrained or evaluated against the frozen Phase 1C splits (deferred strictly to Phase 2).
- `.gitignore` excludes `data/*` except `!data/manifests/` and `!data/manifests/*.json`; accordingly, raw/processed Parquet binaries are checksummed via `data/manifests/SHA256SUMS` rather than tracked directly in Git, and `SHA256SUMS` would require explicit `.gitignore` un-ignoring if intended to be versioned in Git later.
