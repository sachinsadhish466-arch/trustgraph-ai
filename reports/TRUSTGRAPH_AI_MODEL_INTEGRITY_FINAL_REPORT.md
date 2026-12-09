# TRUSTGRAPH AI — Independent Model Integrity & Generalisation Final Report

**Audit Date:** 2026-12-09  
**Git Baseline Audited:** Branch `main` @ `eda7524b0b42e85b51ee73f45681fdc0466ffb45`  
**Audit Posture:** Independent, evidence-driven audit-first review. Zero acceptance thresholds altered; zero existing artifacts deleted.

---

## 1. Executed Verification Commands & Latest Test Outcome
- Diagnostic Suite: `.\.venv\Scripts\python.exe -m scripts.independent_model_integrity_audit` → [model_integrity_diagnostics.json](file:///d:/Banking_project/reports/leakage_audit/model_integrity_diagnostics.json)
- Regression & Platform Suite: `.\.venv\Scripts\python.exe -m pytest -v` → **`30 passed, 40 warnings in 49.00s`** (0 failed, 0 skipped), including 5 new model-integrity tests in [test_model_integrity_audit.py](file:///d:/Banking_project/tests/unit/test_model_integrity_audit.py).

---

## 2. Final Component Decision Matrix (Section 11)

| Component | Verified Status | Mandatory Gates (`>85% Acc`, `>=80% P/R/F1`) | Decision |
|---|---|---|---|
| **Banking fraud** | Verified internal (`99.60%` Acc, `98.78%` F1); Hard-overlapping benchmark (`91.75%` Acc, `71.79%` F1) blocked | Internal gates met; hard-overlap gate failed | **PASS** *(with synthetic separability caveat)* |
| **Money mule detection** | Verified internal (`98.50%` Acc, `89.80%` F1; split-isolated `98.20%` Acc, `87.67%` F1) | Met | **PASS** |
| **Insurance fraud** | Verified internal (`99.81%` Acc, `99.43%` F1); External `MobeenFatimaa 100K` (`A–E`) & `FreeIns 2K` blocked | Internal gates met; external datasets blocked | **PASS** *(internal only; external **BLOCKED**)* |
| **Duplicate claims** | Verified internal (`98.65%` Acc, `82.05%` F1; `ROC-AUC 0.9270`) | Met | **PASS** |
| **Lending anomaly** | Verified internal (`98.85%` Acc, `96.74%` F1); cleanly isolated from credit default | Met | **PASS** |
| **Dormant reactivation** | Zero-shot LightGBM (`ROC-AUC 0.9999`, **`F1 0.0000`, `TP=0, FN=36`** at val thresh `0.25`); `rules_only` (`47.73%` F1) | Recall `0.00%` / F1 `0.00%` | **BLOCKED** |
| **IBM AMLSim** | Mixed unseen `20K_fanin200cycle200` (`Acc 97.52%`, `F1 84.97%`, **`Rec 77.55%`**); temporal cutoff `Rec 68.27%` | Recall `77.55% < 80%` | **BLOCKED** |
| **Graph-enhanced detection** | Temporal `cutoff_ts` verified; lifts AMLSim recall `+13.41%` (`62.42% -> 75.83%`); capacity `83.20%@10%` verified | Operational lift & temporal safety verified *(GSS secondary overlap defect logged)* | **PASS** |
| **RAG investigation copilot** | LangGraph read-only tools, FAISS regulatory + GNOTHEIA v2 search, `mock` synthesizer & approval gate verified | Functional & citation safety verified | **PASS** *(live LLM keys untested)* |

---

## 3. Detailed Review Reports
1. [DORMANT_REACTIVATION_ROOT_CAUSE.md](file:///d:/Banking_project/reports/DORMANT_REACTIVATION_ROOT_CAUSE.md)
2. [INSURANCE_GENERALISATION_REVIEW.md](file:///d:/Banking_project/reports/INSURANCE_GENERALISATION_REVIEW.md)
3. [IBM_AMLSIM_GENERALISATION_REVIEW.md](file:///d:/Banking_project/reports/IBM_AMLSIM_GENERALISATION_REVIEW.md)
4. [SYNTHETIC_DATA_INTEGRITY_REVIEW.md](file:///d:/Banking_project/reports/SYNTHETIC_DATA_INTEGRITY_REVIEW.md)
5. [INDEPENDENT_VALIDATION_REVIEW.md](file:///d:/Banking_project/reports/INDEPENDENT_VALIDATION_REVIEW.md)
6. [MODEL_PROMOTION_GATE_REVIEW.md](file:///d:/Banking_project/reports/MODEL_PROMOTION_GATE_REVIEW.md)

---

## 4. Concluding Technical Findings (7 Mandatory Conclusions)

### 1. What Is Genuinely Working
- **Causal & Temporal Architecture:** `compute_*_features_batch` and `GraphIntelligenceStore` (`cutoff_ts` edge/event filtering) prevent future-event leakage.
- **Promotion Gate Blocking & Registry Rollback:** `check_promotion_gate` + `promote_or_rollback_model` genuinely block high-accuracy/low-recall models (`HTTP 400`), preserve immutable audit logs, and support rollback.
- **Investigation Capacity Ranking:** Top-10% alert prioritization (`2,000` alerts -> `1,501 / 1,804 = 83.20%` recall, `75.05%` precision) is mathematically exact on IBM AMLSim.
- **Zero-Shot Ranking Signal on Dormant Reactivation:** `ROC-AUC = 0.9999` is genuine (`35/36` dormant transactions ranked above `835/836` legit transactions `[0.0126..0.1920]` vs `[0.000001..0.0350]`).

### 2. What Is Still Failing
- **Dormant Reactivation Zero-Shot Classification (`F1 = 0%`, `TP = 0 / 36`)** under validation threshold `0.25`.
- **IBM AMLSim Unseen Mixed Recall (`75.83%–77.55% < 80%`)**, driven by `51.88%` recall on peripheral ring relays (`fraudStep == -1`), and dropping to `68.27%` recall under strict mid-stream temporal cutoffs (`step<=90 -> 149`).
- **External Insurance 100K (`MobeenFatimaa` `A–E`: `36.95%–59.09%` F1)** and **`FreeInsurance 2K` (`35.14%` F1)** fail mandatory gates.
- **Hard Overlapping Banking (`91.75%` Acc, `71.79%` F1)** remains **BLOCKED**.
- **Defect in `GroupShuffleSplit` `unseen_entity_holdouts`:** Grouping solely by `sender_account_token` leaked `44` fraud receivers, `18` fraud devices, and `18` fraud IPs across splits (though primary chronological `60/20/20` splits maintain `0` fraud overlap across all 12 columns).

### 3. Root Causes of Major Failures
- **Dormant Reactivation:** Probability calibration shift on unseen single-tx fraud (`max p = 0.1920 < 0.25` threshold trained on burst/mule rings).
- **Insurance Hardened Ablation:** Upstream MobeenFatimaa label is a synthetic linear sum dominated (`60/127` weight) by `suspicious_documents` (`investigation_derived`), `identity_verified` (`conditional`), and `inconsistent_statements` (`investigation_derived`). Removing non-pre-decision fields leaves low-signal i.i.d. covariates.
- **IBM AMLSim Recall Gap:** Peripheral ring participants have local 1-hop degree/value profiles overlapping normal high-degree peers (`mean in_degree 5.29`, max `122`).
- **Standard Synthetic Banking Over-Separability:** Controlled Test **D** proves `98.17%` F1 from just `amount` + `beneficiary_age` (`log_amount` `AUC = 0.9853`, `beneficiary_age` `AUC = 0.9606`), inflating internal accuracy relative to noisy institutional traffic.

### 4. Was Previous Remediation Successful?
**Mostly Yes — as an Audit, Governance & Leakage-Elimination Exercise; Partially Incomplete for External Generalisation:**
- Successfully eliminated chronological fraud-entity overlap (`0` across all 12 columns), added temporal `cutoff_ts` graph protection, enforced honest gate blocking (`BLOCKED`), lifted AMLSim recall `+12.75%` (`64.80% -> 77.55%`), and proved internal pipeline determinism.
- Remaining defects uncovered here: secondary overlap in single-column `GroupShuffleSplit` unseen-entity check, over-separability of standard synthetic banking data, and peripheral ring recall < 80%.

### 5. What Must Be Corrected Next
1. Fix `unseen_entity_holdouts` in `generator_and_validation_audit.py` to enforce joint zero-overlap across `(sender, receiver, device, ip)` rather than single-column grouping.
2. Add multi-hop inductive GNN (GraphSAGE / GIN) experiments to lift peripheral AMLSim ring relay recall (`fraudStep == -1`) above `80%` cleanly without threshold gaming.
3. Replace internal synthetic default benchmark evaluation targets with calibrated hard-overlapping distributions and acquire institutional/Kaggle (`PaySim`, `IBM AML-Data`) feeds once credentials & licenses permit.
4. Enforce `brier_score` calibration & `PR-AUC` checks inside `check_promotion_gate` alongside existing P/R/F1/Acc gates.

### 6. Components Safe to Continue Engineering Development
- FastAPI scoring/ingestion pipeline, RBAC/tenant isolation, Graph `cutoff_ts` engine, RAG Copilot (`mock`/adapter), Model Registry & Gate Enforcement (`PASS` on governance), and `banking`/`insurance`/`lending` internal feature modules.

### 7. Components That Must NOT Be Used for Real Financial Decisions Today
- **None of the models** in their current synthetic-trained state (`banking_fraud`, `money_mule`, `insurance_fraud`, `duplicate_claims`, `lending_anomaly`, `ibm_amlsim`, `mobeenfatimaa_insurance`, `hard_overlapping_banking`) should ever autonomously freeze accounts, deny claims, or reject loans in a real financial institution. All external/zero-shot models remain strictly **BLOCKED** for production promotion, and internal modules serve strictly as research / advisory triage demonstrators requiring authorized human review.

---

## 5. Exact Files Added or Modified During This Review
- Added diagnostic audit script: [independent_model_integrity_audit.py](file:///d:/Banking_project/scripts/independent_model_integrity_audit.py)
- Added diagnostic output JSON: [model_integrity_diagnostics.json](file:///d:/Banking_project/reports/leakage_audit/model_integrity_diagnostics.json)
- Added targeted Section 8 regression tests: [test_model_integrity_audit.py](file:///d:/Banking_project/tests/unit/test_model_integrity_audit.py)
- Added 7 review reports: [DORMANT_REACTIVATION_ROOT_CAUSE.md](file:///d:/Banking_project/reports/DORMANT_REACTIVATION_ROOT_CAUSE.md), [INSURANCE_GENERALISATION_REVIEW.md](file:///d:/Banking_project/reports/INSURANCE_GENERALISATION_REVIEW.md), [IBM_AMLSIM_GENERALISATION_REVIEW.md](file:///d:/Banking_project/reports/IBM_AMLSIM_GENERALISATION_REVIEW.md), [SYNTHETIC_DATA_INTEGRITY_REVIEW.md](file:///d:/Banking_project/reports/SYNTHETIC_DATA_INTEGRITY_REVIEW.md), [INDEPENDENT_VALIDATION_REVIEW.md](file:///d:/Banking_project/reports/INDEPENDENT_VALIDATION_REVIEW.md), [MODEL_PROMOTION_GATE_REVIEW.md](file:///d:/Banking_project/reports/MODEL_PROMOTION_GATE_REVIEW.md), [TRUSTGRAPH_AI_MODEL_INTEGRITY_FINAL_REPORT.md](file:///d:/Banking_project/reports/TRUSTGRAPH_AI_MODEL_INTEGRITY_FINAL_REPORT.md)
*(No existing model weights, thresholds, generators, or historical evaluation outputs were modified or overwritten.)*
