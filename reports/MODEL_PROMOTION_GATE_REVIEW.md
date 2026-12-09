# Model Promotion Gate — Independent Governance Review

**Review Date:** 2026-12-09  
**Source Audited:** [metrics.py](file:///d:/Banking_project/ml/evaluation/metrics.py) (`check_promotion_gate`), [registry.py](file:///d:/Banking_project/ml/training/registry.py) (`register_trained_models`, `promote_or_rollback_model`), [routers.py](file:///d:/Banking_project/backend/api/routers.py) (`POST /api/v1/models/{model_id}/promote`)

---

## 1. Mandatory Gate Criteria Verified
Unchanged enforcement thresholds in [metrics.py](file:///d:/Banking_project/ml/evaluation/metrics.py):
- `accuracy > 0.85` (strictly greater than `85.00%`)
- `precision >= 0.80` (`>= 80.00%`)
- `recall >= 0.80` (`>= 80.00%`)
- `f1_score >= 0.80` (`>= 80.00%`)

### Observed Gate Enforcement Verification
1. **High Accuracy Does NOT Override Recall/Precision Failures (Verified):**
   - `ibm_amlsim_graph_enhanced` (`Acc = 97.57%`, `F1 = 84.92%`, **`Recall = 75.83% < 80%`**) → **BLOCKED**
   - `A_pre_decision_with_automated_checks` (`Acc = 85.57%`, **`Precision = 68.22%`, `Recall = 52.11%`, `F1 = 59.09%`**) → **BLOCKED**
   - `free_insurance_sample_2k` (`Acc = 88.00%`, **`Precision = 31.71%`, `Recall = 39.39%`, `F1 = 35.14%`**) → **BLOCKED**
   - `hard_overlapping_banking` (`Acc = 91.75%`, **`Precision = 67.74%`, `Recall = 76.36%`, `F1 = 71.79%`**) → **BLOCKED**
   - `banking_unseen_dormant_reactivation` (`Acc = 95.87%`, **`Precision = 0.00%`, `Recall = 0.00%`, `F1 = 0.00%`**) → **BLOCKED**
2. **API Registry Enforcement Verified:** `promote_or_rollback_model` checks `if target_stage == "APPROVED" and not model.promotion_gate_passed: raise HTTPException(status_code=400, ...)` — verified by `test_model_promotion_gate_and_rollback` and `test_validation_only_threshold_calibration_and_high_acc_gate_blocking`.
3. **Rollback & Audit Verified:** Rollback to prior `APPROVED` version archives active model, writes `rollback_from_version`, invalidates `ModelBundleCache`, and appends immutable `AuditLog`.

---

## 2. Governance Caveats Identified
- **Missing Automated Drift / Latency Gate Criteria in `check_promotion_gate`:** While `check_promotion_gate` enforces Accuracy/Precision/Recall/F1 strictly and `compute_classification_metrics` computes `brier_score`, `ROC-AUC`, `PR-AUC`, `FPR`, `FNR`, and `recall_at_capacity`, `check_promotion_gate` does **not** automatically fail promotion on poor Brier calibration or excessive false-positive rate if P/R/F1/Acc pass. Calibration (`brier_score`) and `PR-AUC` currently require manual reviewer inspection.
- **Registry Provenance Link:** Internal production bundles pass `validate_feature_provenance`, whereas external research scripts enforce their own checks; unifying `validate_feature_provenance` directly inside `trainer.py` before every fit further strengthens defense-in-depth.
- **Gate Verdict:** **PASS** (Gate enforcement accurately blocks every non-compliant model without exception).
