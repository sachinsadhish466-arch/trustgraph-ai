# Independent 5-Way Validation & Model Acceptance Report (Tasks 5 & 6)

**Acceptance Gate Criteria:** Accuracy > 85.00%, Precision >= 80.00%, Recall >= 80.00%, F1 >= 80.00%. Models failing any gate remain **BLOCKED**.
**Protocol:** Train-only preprocessing, scaling, & resampling; Validation-only threshold selection & Isotonic calibration; Untouched final test set.

## 1. Chronological Holdout (Internal Production Models, 60/20/20)
| Task | Test N | Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `banking_fraud` | 1000 | 0.9960 | 0.9878 | 0.9878 | 0.9878 | 0.9973 | 0.9918 | 0.0024 | 0.0064 | **PASSED** |
| `money_mule` | 1000 | 0.9850 | 0.8354 | 0.9706 | 0.8980 | 0.9962 | 0.9385 | 0.0139 | 0.0141 | **PASSED** |
| `insurance_fraud` | 520 | 0.9981 | 1.0000 | 0.9886 | 0.9943 | 1.0000 | 1.0000 | 0.0000 | 0.0040 | **PASSED** |
| `duplicate_claims` | 520 | 0.9865 | 0.8421 | 0.8000 | 0.8205 | 0.9270 | 0.8369 | 0.0060 | 0.0129 | **PASSED** |
| `lending_anomaly` | 520 | 0.9885 | 0.9468 | 0.9889 | 0.9674 | 0.9993 | 0.9972 | 0.0116 | 0.0080 | **PASSED** |

## 2. Unseen-Entity Holdout (0 Entity Overlap vs Train+Val)
| Holdout | Entity Column | Entity Overlap | Test N (Pos) | Acc | Precision | Recall | F1 | ROC-AUC | Gate |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `banking_unseen_entities` | `sender_account_token` | 0 | 1250 (250) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | **PASSED** |
| `insurance_unseen_entities` | `claimant_token` | 0 | 631 (115) | 0.9826 | 0.9643 | 0.9391 | 0.9515 | 0.9980 | **PASSED** |
| `lending_unseen_entities` | `applicant_token` | 0 | 650 (103) | 0.9785 | 0.9684 | 0.8932 | 0.9293 | 0.9884 | **PASSED** |

## 3. Unseen-Network Holdout (Split-Isolated Causal Extraction + Disjoint Networks)
| Task | Test N | Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `banking_fraud` | 1000 | 0.9970 | 0.9879 | 0.9939 | 0.9909 | 0.9988 | 0.9955 | **PASSED** |
| `money_mule` | 1000 | 0.9820 | 0.8205 | 0.9412 | 0.8767 | 0.9913 | 0.9105 | **PASSED** |
| `insurance_fraud` | 520 | 0.9827 | 0.9158 | 0.9886 | 0.9508 | 0.9996 | 0.9981 | **PASSED** |
| `duplicate_claims` | 520 | 0.9865 | 0.8421 | 0.8000 | 0.8205 | 0.9527 | 0.8382 | **PASSED** |
| `lending_anomaly` | 520 | 0.9769 | 0.8980 | 0.9778 | 0.9362 | 0.9988 | 0.9952 | **PASSED** |

## 4. Scenario Holdout (Zero-Shot Unseen Fraud Typology)
| Held-Out Scenario | Test N (Pos) | Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `banking_unseen_circular_layering` | 974 (138) | 0.9990 | 0.9928 | 1.0000 | 0.9964 | 1.0000 | 1.0000 | **PASSED** |
| `banking_unseen_dormant_reactivation` | 872 (36) | 0.9587 | 0.0000 | 0.0000 | 0.0000 | 0.9999 | 0.9969 | **BLOCKED** |
| `insurance_unseen_provider_collusion` | 558 (126) | 0.9749 | 0.9912 | 0.8968 | 0.9417 | 0.9981 | 0.9941 | **PASSED** |
| `lending_unseen_introducer_ring` | 505 (75) | 0.9802 | 0.9452 | 0.9200 | 0.9324 | 0.9963 | 0.9837 | **PASSED** |

## 5. External Dataset Holdouts & Hard Overlapping Benchmark
| Benchmark | Provenance Scope | Test N | Acc | Precision | Recall | F1 | ROC-AUC | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ibm_amlsim_graph_enhanced` | Structural+Temporal (No fraudStep) | 20,000 | 0.9757 | 0.9647 | 0.7583 | 0.8492 | 0.9641 | **BLOCKED** |
| `ins100k_A_pre_decision_with_automated_checks` | Provenance-Audited | 20,000 | 0.8557 | 0.6822 | 0.5211 | 0.5909 | 0.7968 | **BLOCKED** |
| `ins100k_B_behavioral_transactional_only` | Provenance-Audited | 20,000 | 0.7332 | 0.3503 | 0.3908 | 0.3695 | 0.6296 | **BLOCKED** |
| `ins100k_E_strict_zero_review_pre_decision` | Provenance-Audited | 20,000 | 0.6930 | 0.3311 | 0.5246 | 0.4060 | 0.6441 | **BLOCKED** |
| `free_insurance_sample_2k` | Intake Sample (CC-BY-NC-4.0) | 400 | 0.8800 | 0.3171 | 0.3939 | 0.3514 | 0.7426 | **BLOCKED** |
| `hard_overlapping_banking` | Overlapping Benign vs Stealth Fraud | 800 | 0.9175 | 0.6774 | 0.7636 | 0.7179 | 0.9331 | **BLOCKED** |