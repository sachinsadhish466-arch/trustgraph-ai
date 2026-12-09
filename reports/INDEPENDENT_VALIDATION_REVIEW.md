# Independent Validation Framework — Methodological Audit

**Review Date:** 2026-12-09  
**Source Audited:** [trainer.py](file:///d:/Banking_project/ml/training/trainer.py), [external_benchmarks.py](file:///d:/Banking_project/ml/training/external_benchmarks.py), [amlsim_generalisation.py](file:///d:/Banking_project/ml/training/amlsim_generalisation.py), [generator_and_validation_audit.py](file:///d:/Banking_project/ml/evaluation/generator_and_validation_audit.py)

---

## 1. Split Strategy, Counts, Overlaps & Provenance Matrix

| Validation Regime | Dataset (Time Range) | Total / Split N | Test + / - (% Pos) | Entity Overlap | Network / Secondary Overlap | Preprocessing / Threshold / Calibration Source | Gate / Audit Verdict |
|---|---|---|---|---:|---:|---|---|
| **1. Chronological Holdout** | Internal Banking (`2026-09-01` to `2026-10-30`) | `5,000` (`3000/1000/1000`) | `164` / `836` (`16.40%`) | Fraud: `0` | Fraud `receiver/dev/ip`: **`0`** (`410/364/276` legit) | Train: Scaler+IsoBounds · Val: Calibrator+Thresh · Test: untouched | **PASS** (clean separation) |
| **1b. Chronological Insurance / Lending** | Internal Ins (`2,600`), Loan (`2,600`) (`60d`) | `1560/520/520` | Ins `88`/`432` (`16.92%`); Loan `90`/`430` (`17.31%`) | Fraud: `0` | Fraud secondary cols: **`0`** (`0` overlap) | Train-only scaling/iso; Val-only calibration/thresh; Test untouched | **PASS** (clean separation) |
| **2. Split-Isolated Unseen-Network** | Same final 20% window, features recomputed from scratch | `1,000` (Bank) / `520` (Ins/Loan) | Same untouched 20% slices | Fraud: `0` | Zero train/val feature history carry-over | Uses frozen production bundles without touching test | **PASS** |
| **3. `GroupShuffleSplit` Unseen-Entity (DEFECT FOUND)** | Internal Banking grouped by `sender_account_token` ONLY | `1,250` test (`25%`) | `250` / `1,000` (`20.00%`) | Sender: `0` | **DEFECT: Fraud overlap `44` receivers, `18` devices, `18` IPs** | `GroupShuffleSplit` broke chronological disjoint pools! | **DEFECT IDENTIFIED** *(invalidates zero-network claim for GSS split)* |
| **4. External Dataset Holdouts** | `IBM AMLSim` (`32k/8k/20k` steps `1–149`), `MobeenFatimaa 100K` (`60k/20k/20k`), `FreeIns 2K` | `20,000` / `20,000` / `400` | AMLSim `1804/18196` (`9.02%`); Ins `3999/16001` (`19.99%`); Free `33/367` (`8.25%`) | `20K_fanin200cycle200` is 100% separate graph | Train & Val transductive inside `cycle200+fanin200`; Test 100% separate | Train-only encoding/scaling/resampling; Val-only calibration/thresh | **BLOCKED** (Gate blocks non-compliant recall/F1) |
| **5. Zero-Shot Scenario Holdout** | Internal splits with 1 pattern omitted from Train+Val | `974` (`circular`), `872` (`dormant`), `558` (`collusion`), `505` (`introducer`) | `138/836`, `36/836`, `126/432`, `75/430` | Test positives disjoint | Recomputed causally by timestamp on test | Train-only fit; Val-only threshold | **PARTIAL / BLOCKED** (`dormant` F1=`0.0000`) |
| **6. Hard Overlapping Banking** | `generate_hard_overlapping_banking` (`60d`, `4,000`) | `2400/800/800` | `110` / `690` (`13.75%`) | Fraud: `0` | Fraud `sender/receiver/device`: `0` | Train-only scaling; Val-only thresh | **BLOCKED** (`F1 = 0.7179`) |

---

## 2. Verification of Boundary Compliance Rules
- **No Test-Set Resampling / Feature Selection / Threshold Tuning / Calibration:** Verified across [trainer.py](file:///d:/Banking_project/ml/training/trainer.py), [amlsim_generalisation.py](file:///d:/Banking_project/ml/training/amlsim_generalisation.py), [insurance_ablation.py](file:///d:/Banking_project/ml/evaluation/insurance_ablation.py), and [external_benchmarks.py](file:///d:/Banking_project/ml/training/external_benchmarks.py), and locked by `test_test_set_immutability_during_threshold_and_calibration`.
- **Identified Split Defect in `unseen_entity_holdouts`:** Grouping `GroupShuffleSplit` solely on `sender_account_token` (or `claimant_token`/`applicant_token`) ignored shared fraud `receiver_account_token` (`44` overlaps), `device_token` (`18` overlaps), and `ip_token` (`18` overlaps). By contrast, **Chronological `60/20/20`** (`Split #1`) and **Split-Isolated Unseen-Network (`Split #2`)** enforce `0` fraud overlap across ALL 12 primary and secondary network identifiers! Future upgrades to `unseen_entity_holdouts` should enforce joint multi-column filtering rather than single-column grouping.
