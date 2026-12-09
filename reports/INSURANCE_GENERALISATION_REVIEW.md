# Insurance Fraud Generalisation — Independent Model Validation Review

**Review Date:** 2026-12-09  
**Internal `insurance_fraud` Gate Status:** **PASS** (Chronological, Split-Isolated & Disjoint-Entity Internal Benchmarks — caveats in Section 3)  
**External `MobeenFatimaa 100K` (`A–E`) & `FreeInsurance 2K` Gate Status:** **BLOCKED**

---

## 1. Source Files & Datasets Examined
- Internal causal features: [insurance.py](file:///d:/Banking_project/ml/features/insurance.py) (`INSURANCE_FEATURE_COLUMNS`, 13 features)
- Internal synthetic generator: [generators.py](file:///d:/Banking_project/database/seed/generators.py) (lines 341–566)
- External 100K ablation script: [insurance_ablation.py](file:///d:/Banking_project/ml/evaluation/insurance_ablation.py)
- Upstream MobeenFatimaa generator source: [generate_dataset.py](file:///d:/Banking_project/data/raw/insurance/synthetic_claims/scripts/generate_dataset.py), [constants.py](file:///d:/Banking_project/data/raw/insurance/synthetic_claims/scripts/constants.py), [utils.py](file:///d:/Banking_project/data/raw/insurance/synthetic_claims/scripts/utils.py)
- Raw results: [insurance_hardened_ablation.json](file:///d:/Banking_project/reports/leakage_audit/insurance_hardened_ablation.json), [model_integrity_diagnostics.json](file:///d:/Banking_project/reports/leakage_audit/model_integrity_diagnostics.json)

---

## 2. Provenance Classification Summary (Special Audit Columns)

| Field | Transformation / Usage | Calculation & Availability Time | Pre-Decision Safe? | Affected by Settlement/Investigation? | Root Findings |
|---|---|---|---|---|---|
| `claim_status` | String enum | Claim settlement (`Denied` iff `fraudulent=='Yes'`) | **NO (`post_decision`)** | Yes | Deterministic label leak (`100%` Denied on fraud) |
| `approved_amount` | Float | Claim settlement (`0.0` iff `fraudulent=='Yes'`) | **NO (`post_decision`)** | Yes | Deterministic zeroing on fraud |
| `payout_amount` | Float | Claim disbursement (`0.0` iff `fraudulent=='Yes'`) | **NO (`post_decision`)** | Yes | Deterministic zeroing on fraud |
| `claim_duration_days` | Integer days | Claim closure | **NO (`post_decision`)** | Yes | Lifecycle duration unavailable at FNOL intake |
| `fraud_risk_score` | Int `0–100` | Target formula output (`score+N(0,4)>=22`) | **NO (`target`)** | Label-derived | Directly encodes `fraudulent` |
| `suspicious_documents` | Boolean `Yes/No` | Un-timestamped SIU/adjuster triage | **NO (`investigation_derived`)** | Yes | `+25` weight vs threshold `22` (`92.94%` fraud rate when `Yes`) |
| `inconsistent_statements` | Boolean `Yes/No` | Post-FNOL adjuster/claimant interview | **NO (`investigation_derived`)** | Yes | `+15` weight (`50.24%` fraud rate when `Yes`) |
| `identity_verified` | Boolean `Yes/No` | `intake_ekyc` IF automated, else manual | **CONDITIONAL (`pre_decision_conditional`)** | Conditional | `+20` weight when `No` (`69.05%` fraud rate) |
| Protected cols (`age`, `gender`, `marital_status`) | Demographics | Policy origination | **NO (`protected`)** | Governance prohibited | Blocked in all TRUSTGRAPH schemas |

All 13 features in [insurance.py](file:///d:/Banking_project/ml/features/insurance.py) (`log_claim_amount`, `amount_vs_type_baseline`, `days_policy_to_incident`, `days_incident_to_submission`, `is_early_claim`, `doc_hash_reuse_count`, `claimant_prior_claims`, `policy_prior_claims`, `shared_payment_claimants`, `provider_claim_volume`, `agent_claim_volume`, `agent_provider_pair_count`, `num_supporting_docs`) were verified **causal pre-decision** (`< submission_date` for all historical/graph counts).

---

## 3. Root Cause of External Hardened-Ablation Collapse (Why `40.60%–59.09%` F1 Occurs)
Inspecting `generate_dataset.py` + `constants.py` proves the poor performance is **NOT** caused by pipeline bugs, overfitting, bad splits, or timestamp errors — it is **caused directly by the synthetic label-generation formula in `MobeenFatimaa`**:
1. Every attribute is sampled independently (`suspicious_documents` `8%`, `identity_verified='No'` `8%`, `inconsistent_statements` `9%`).
2. Only those 3 review/lookup columns carry dominant weight (`60/127` points). Once `suspicious_documents` and `inconsistent_statements` are properly excluded as `investigation_derived` (Experiment A -> `59.09%` F1, `ROC-AUC = 0.7968`, `TN=15,030/FP=971/FN=1,915/TP=2,084`), and conditional automated checks are stripped (Experiment E -> `40.60%` F1, `ROC-AUC = 0.6441`, `TN=11,762/FP=4,239/FN=1,901/TP=2,098`), the remaining intake columns have inherently weak class separation (`B_behavioral_transactional_only` F1 `36.95%`, `ROC-AUC = 0.6296`).
3. Furthermore, external `FreeInsuranceClaims100M` (`2,000`-row sample, `N=400` test, `8.25%` pos) achieved `88.00%` Acc but `35.14%` F1 (`ROC-AUC = 0.7426`) — **BLOCKED** due to limited intake covariates (`7` basic columns without network/document-hash linkage).

## 4. Internal `insurance_fraud` Scenario Breakdown (`N=520` Test)
- `duplicate_doc_hash` (`N=20`): `19/20` (`95.00%`)
- `provider_agent_collusion` (`N=28`): `28/28` (`100.00%`)
- `shared_payment_cluster` (`N=23`): `23/23` (`100.00%`)
- `suspiciously_early_claim` (`N=17`): `17/17` (`100.00%`)
- `legitimate` (`N=432`): `0/432` false positives (`0.00%`)

*Caveat:* High internal accuracy (`99.81%`) reflects structured scenario separation in internal synthetic claims data rather than generalization to arbitrary external claims feeds (which remain **BLOCKED**).
