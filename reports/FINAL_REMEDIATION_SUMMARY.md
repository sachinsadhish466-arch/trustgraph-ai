# TRUSTGRAPH AI — External Generalisation & Feature Integrity Remediation Summary

**Audit & Validation Date:** 2026-12-09  
**Acceptance Gate Criteria:** Accuracy > 85.00%, Precision >= 80.00%, Recall >= 80.00%, F1 >= 80.00% (models failing any criterion remain **BLOCKED**).

---

## 1. Executive Summary & Remediation Outcomes

| Audit Stream | Key Finding / Improvement | Final Gate Status | Report Path |
|---|---|---|---|
| **Task 1 — Feature Provenance & Temporal Cutoff Hardening** | Audited 54 internal production features + 59 external Insurance 100K features + IBM AMLSim features (`fraudStep` excluded). Hardened `GraphIntelligenceStore` and `scoring_service.py` with `cutoff_ts` temporal filtering (`ts_epoch < cutoff_epoch`) to prevent out-of-order future-edge leakage. | **VERIFIED** | `reports/FEATURE_PROVENANCE_AUDIT.md` |
| **Task 2 — Insurance Hardened-Ablation Investigation** | Proved root cause of MobeenFatimaa 100K collapse: `suspicious_documents` (`+25`), `identity_verified='No'` (`+20`), and `inconsistent_statements` (`+15`) drive `60/127` weight points in an i.i.d. threshold formula (`>=22`). Classifying `suspicious_documents` & `inconsistent_statements` as `investigation_derived` and `claim_duration_days` as `post_decision` drops strict intake models (`E`) to `0.6930` Acc / `0.4060` F1 (`A`: `0.8557` Acc / `0.5909` F1). | **BLOCKED** (All A–E) | `reports/INSURANCE_HARDENED_ABLATION_ANALYSIS.md` |
| **Task 3 — IBM AMLSim Unseen-Network Generalisation** | Multi-topology validation + $O(V+E)$ SCC cycle/ego/dispersion/pass-through graph features boosted unseen mixed-network (`20K_fanin200cycle200`, N=20,000) Recall from **`0.6480` -> `0.7755`** (`lightgbm_resampled_calibrated`) and F1 from **`0.7814` -> `0.8501`** (`hybrid_graph_calibrated`), ROC-AUC `0.9215` -> `0.9662`. Remains **BLOCKED** because `0.7583`/`0.7755` recall is below `0.80` (`fraudStep==-1` ring peripheral nodes achieve `0.5188` recall vs `1.0000` on `fraudStep>=0` hubs). | **BLOCKED** | `reports/IBM_AMLSIM_GENERALISATION_REPORT.md` |
| **Task 4 — Synthetic Generator Audit & Hard Benchmark** | Confirmed zero label-string/ID/score leakage in `database/seed/generators.py`, measured univariate ROC-AUC (`0.90–0.98`), verified multi-feature redundancy under top-1 drop ablation, and built `generate_hard_overlapping_banking` (N=4,000, `0` entity overlap): LightGBM achieves `0.9213` Acc / `0.6897` F1 / `0.9508` ROC-AUC (`hybrid_graph_ml`: `0.9175` Acc / `0.7179` F1). | **BLOCKED** (Hard Banking) | `reports/SYNTHETIC_GENERATOR_INTEGRITY_AUDIT.md` |
| **Task 5 & 6 — 5-Way Independent Validation** | Consolidated Chronological, Entity-Disjoint (`GroupShuffleSplit`, `overlap=0`), Split-Isolated Unseen-Network, Zero-Shot Scenario Holdout, and External Dataset holdouts. Internal production verticals pass chronological, unseen-entity, and split-isolated unseen-network gates (`>=0.9769` Acc, `>=0.8205` F1). Unseen `dormant_reactivation` (`0.0000` F1 without rule fusion) remains **BLOCKED**. | **MIXED (Honest Gate Enforcement)** | `reports/INDEPENDENT_VALIDATION_REPORT.md` |

---

## 2. Exact Commands Executed & Latest Observed Results

```powershell
.\.venv\Scripts\python.exe -m ml.evaluation.provenance
.\.venv\Scripts\python.exe -m ml.evaluation.insurance_ablation
.\.venv\Scripts\python.exe -m ml.training.amlsim_generalisation
.\.venv\Scripts\python.exe -m ml.evaluation.generator_and_validation_audit
.\.venv\Scripts\python.exe -m pytest -v
```

- **`pytest -v` Outcome**: **`23 passed, 33 warnings in 45.22s`** (0 failed, 0 skipped), including 4 new governance regression tests in `tests/unit/test_remediation_governance.py`.

---

## 3. Files Modified & Created

### Source Code & Tests
- `graph/store.py`: Added timestamped auxiliary indices and `cutoff_ts` temporal filtering (`ts_epoch < cutoff_epoch`) to `get_banking_signals`, `get_insurance_signals`, and `get_lending_signals`.
- `backend/services/scoring_service.py`: Passed event timestamps to `ingest_claim` / `ingest_loan` and `cutoff_ts` to graph signal lookups.
- `ml/evaluation/provenance.py`: Complete feature provenance registry and `validate_feature_provenance` enforcement validator.
- `ml/evaluation/insurance_ablation.py`: 5-experiment (A–E) hardened-ablation suite with SHAP, gain importances, confusion matrices, and calibration.
- `ml/training/amlsim_generalisation.py`: IBM AMLSim cross-topology, $O(V+E)$ SCC/cycle/ego/flow feature engineering, training-only resampling, validation calibration/threshold plots, capacity analysis, and temporal cutoff shift evaluation.
- `ml/evaluation/generator_and_validation_audit.py`: Univariate separability audit, drop-top-1 ablation, difficult overlapping-distribution benchmark (`generate_hard_overlapping_banking`), `GroupShuffleSplit` unseen-entity holdouts, and zero-shot scenario holdouts.
- `tests/unit/test_remediation_governance.py`: 4 regression tests verifying post-decision/protected/unknown/conditional feature rejection, `cutoff_ts` out-of-order graph isolation, zero entity overlap & absence of label-derived features, and validation-only calibration plus high-accuracy/low-recall gate blocking.

### Generated Audit Reports & Artifacts
- `reports/FEATURE_PROVENANCE_AUDIT.md` (`reports/leakage_audit/feature_provenance_matrix.json`)
- `reports/INSURANCE_HARDENED_ABLATION_ANALYSIS.md` (`reports/leakage_audit/insurance_hardened_ablation.json`)
- `reports/IBM_AMLSIM_GENERALISATION_REPORT.md` (`reports/leakage_audit/ibm_amlsim_generalisation.json`)
- `reports/SYNTHETIC_GENERATOR_INTEGRITY_AUDIT.md`
- `reports/INDEPENDENT_VALIDATION_REPORT.md` (`reports/leakage_audit/independent_validation_summary.json`)
- `reports/FINAL_REMEDIATION_SUMMARY.md`
- `reports/plots/amlsim_pr_curve.png`
- `reports/plots/amlsim_threshold_recall.png`

---

## 4. Remaining Honest Limitations

1. **IBM AMLSim Ring-Member Recall (`0.7583`–`0.7755` overall vs `>=0.80` gate)**: Hub/trigger nodes (`fraudStep >= 0`, N=898) achieve `1.0000` recall, while low-activity peripheral ring participants (`fraudStep == -1`, N=906) achieve `0.5188` recall using purely local/1-hop-ego tabular statistics on unseen `20K_fanin200cycle200`. Exceeding `0.80` recall without threshold gaming likely requires inductive neighborhood message-passing (e.g., GraphSAGE) over 2–3 hop account motifs.
2. **External Insurance 100K (`MobeenFatimaa`) Pre-Decision Ceiling**: Because the dataset's ground-truth label was generated via independent i.i.d. draws heavily weighted toward `suspicious_documents` (`+25`), `identity_verified` (`+20`), and `inconsistent_statements` (`+15`), strict intake behavioral features alone (`E`) only separate `~0.6441` ROC-AUC / `0.4060` F1. Real-world insurance fraud detection requires entity relationship graphs and multi-claim temporal history not modeled in row-wise i.i.d. tabular generators.
3. **Zero-Shot Typology Shift**: Supervised LightGBM fails completely (`0.0000` F1) on `dormant_reactivation` when that entire fraud pattern is withheld from training, demonstrating why hybrid rule fusion + unsupervised anomaly detection remain mandatory safeguards in production.
4. **Kaggle External Benchmarks Not Present**: Local access still lacks `~/.kaggle/kaggle.json` (`ibm_aml`, `paysim`, `ulb_creditcard`, `ieee_cis`, `home_credit`), so external benchmarking covers IBM AMLSim, MobeenFatimaa 100K, GNOTHEIA v1/v2, and FreeInsuranceClaims100M (2K sample).
