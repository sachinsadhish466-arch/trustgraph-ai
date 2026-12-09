# TRUSTGRAPH AI — MLOps Readiness Report

**Verification Date:** 2026-12-09  
**Classification:** **VERIFIED (Registry, Gating, Rollback, Provenance) / PARTIALLY VERIFIED (Evidently HTML Export & External Generalisation)**

---

## 1. MLOps Lifecycle Verification

| Capability | Module / Artifact | Verification Result | Status |
|---|---|---|---|
| **Model Registry & Versioning** | `ml/training/registry.py`, `ModelRegistryRecord`, MLflow SQLite (`data/mlflow.db`) | All 5 trained internal tasks (`banking_fraud`, `money_mule`, `insurance_fraud`, `duplicate_claims`, `lending_anomaly`) persist with version, stage, metrics, artifact path, and `mlflow_run_id`. | **VERIFIED** |
| **Mandatory Promotion Gate Blocking** | `check_promotion_gate` (`ml/evaluation/metrics.py`), `POST /api/v1/models/{id}/promote` | Rejects `APPROVED` stage (`HTTP 400`) whenever `Accuracy <= 0.85` OR `Precision/Recall/F1 < 0.80` (`test_model_promotion_gate_and_rollback`, `test_validation_only_threshold_calibration_and_high_acc_gate_blocking`). | **VERIFIED** |
| **Model Rollback & Cache Invalidation** | `promote_or_rollback_model` + `get_bundle_cache().invalidate()` | Re-activating an `ARCHIVED` prior version archives the current `APPROVED` model, records `rollback_from_version`, clears bundle cache, and writes an `AuditLog` (`test_model_promotion_gate_and_rollback`). | **VERIFIED** |
| **Feature Provenance Gate** | `ml/evaluation/provenance.py` (`validate_feature_provenance`) | Explicitly classifies internal + external columns (`pre_decision`, `investigation_derived`, `post_decision`, `protected`, `unknown`) and raises `ValueError` on unsafe columns. | **VERIFIED** |
| **Data & Benchmark Lineage** | `data/manifests/datasets.json`, SHA-256 checksums, `reports/leakage_audit/*.json` | Tracks dataset URLs, licenses, SHA-256 hashes, row counts, and leakage overlap (`0`). | **VERIFIED** |
| **Drift Monitoring** | `monitoring/drift.py`, `POST /api/v1/data-quality/run-drift` | SciPy 2-sample KS test runs reliably (`7.336 s` for 5,000 rows) and outputs `monitoring/reports/drift_summary.json`, **but** `evidently==0.7.23` HTML report generation returned `evidently_html_generated: false` (API compatibility fallback). | **PARTIALLY VERIFIED** |
| **External Generalisation Gate Enforcement** | `ibm_amlsim_generalisation.py`, `insurance_ablation.py`, `generator_and_validation_audit.py` | External models failing recall/F1 thresholds remain **BLOCKED** (`IBM AMLSim` `0.7755` recall, External Insurance hardened ablation `0.4060` F1, Hard Banking `0.7179` F1). | **BLOCKED (Working as Designed)** |

---

## 2. Production MLOps Gaps Remaining
- **Automated Shadow / Canary Traffic Splitting:** Model approval switches active version globally per task (`APPROVED` vs `ARCHIVED`) without percentage-based canary routing.
- **Evidently `0.7.23` HTML Report Sync:** `monitoring/drift.py` caught the API mismatch cleanly and fell back to KS statistics, so interactive HTML drift snapshots need alignment with Evidently `0.7.23`'s snapshot schema.
- **Automated Retraining Orchestration:** Training runs via `scripts.train_all` / CI rather than an Airflow/Prefect scheduled pipeline.
