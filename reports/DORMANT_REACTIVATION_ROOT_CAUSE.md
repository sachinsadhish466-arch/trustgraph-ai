# Dormant Account Reactivation — Independent Root-Cause Review

**Review Date:** 2026-12-09  
**Git Baseline:** Branch `main` @ `eda7524b0b42e85b51ee73f45681fdc0466ffb45`  
**Status:** **BLOCKED** (Zero-shot supervised detection fails mandatory recall & F1 gates)

---

## 1. Investigation Scope & Source Files Examined
- [generator_and_validation_audit.py](file:///d:/Banking_project/ml/evaluation/generator_and_validation_audit.py) (`scenario_holdouts`, `banking_unseen_dormant_reactivation`)
- [banking.py](file:///d:/Banking_project/ml/features/banking.py) (`compute_banking_features_batch`, `is_dormant_reactivation`)
- [metrics.py](file:///d:/Banking_project/ml/evaluation/metrics.py) (`tune_threshold_on_validation`, `compute_classification_metrics`)
- [generators.py](file:///d:/Banking_project/database/seed/generators.py) (`dormant_reactivation` generator block, lines 286–308)
- Diagnostic script executed: `.\.venv\Scripts\python.exe -m scripts.independent_model_integrity_audit` ([model_integrity_diagnostics.json](file:///d:/Banking_project/reports/leakage_audit/model_integrity_diagnostics.json))

---

## 2. Exact Diagnostic Verification (All 12 Required Checks)

1. **Class Encoding:** Verified `clf.classes_ = [0, 1]` (`0` = legitimate, `1` = `dormant_reactivation`).
2. **Probability Column Ordering & Score Direction:** Verified `clf.predict_proba(X)[:, 1]` outputs probability of positive class `1` cleanly.
3. **Dataset Distribution:**
   - **Train (`N=2,981`):** `443` positives (other 4 fraud patterns ONLY — zero `dormant_reactivation`), `2,538` negatives.
   - **Validation (`N=991`):** `165` positives (other 4 fraud patterns ONLY — zero `dormant_reactivation`), `826` negatives.
   - **Test (`N=872`):** `36` `dormant_reactivation` positives (`4.13%`), `836` chronological legit negatives (`95.87%`).
4. **Probability Separation vs Threshold Selection (`val_selected_threshold = 0.25`):**
   - Validation threshold sweep (`0.05..0.50`): `val_f1 = 0.9910` at `0.05..0.20`, peaking at **`val_f1 = 0.9940` (`val_prec = 0.9880`, `val_rec = 1.0000`) at threshold `0.25`**.
   - **Test Positive Probabilities (`N=36` dormant transactions):** `min = 0.012554`, `median = 0.132695`, **`max = 0.191968`**.
   - **Test Negative Probabilities (`N=836` legit transactions):** `min = 0.000001`, `median = 0.000003`, `95th pct = 0.000072`, `max = 0.035009`. **Only `1` negative out of `836` exceeded `0.012554`**.
5. **Consistency Check (ROC-AUC vs F1):**
   - **`ROC-AUC = 0.9999`** and **`PR-AUC = 0.9969`** are **mathematically genuine**, because `35/36` dormant positives ranked strictly higher than `835/836` legit negatives (`[0.0126..0.1920]` vs `[0.000001..0.0350]`).
   - Because **`max(p_pos) = 0.191968 < 0.25`**, the confusion matrix at threshold `0.25` is **`TN=836, FP=0, FN=36, TP=0`** → Accuracy `0.9587`, Precision `0.0`, Recall `0.0`, **`F1 = 0.0000`**.

---

## 3. Root Cause Analysis

1. **Zero-Shot Unseen Typology Shift (Model Calibration Collapse Below Threshold):** When `dormant_reactivation` is withheld from training, LightGBM only sees high-velocity bursts (`tx_count_1h`), mule fan-in hubs (`receiver_unique_senders`), 3-hop cycles, and large shared device rings (`p ~ 0.95+`). Dormant reactivation transactions generate **1 single NEFT transfer (`Rs 45k–195k`)** with `beneficiary_age <= 1` (`mean = 0.50`) and low device sharing (`mean = 0.78`). Additionally, `19` cold-start legit rows in training also triggered `is_dormant_reactivation == 1.0`. Thus tree leaves pushed dormant rows to moderate probability (`0.013–0.192`) — clearly distinguishable from baseline legit traffic (`0.000003`), yet strictly below the `0.25` decision boundary tuned on non-dormant fraud!
2. **`rules_only` Baseline Check on Exact Same Split:** Applying deterministic business rules (`ml/rules.py`) caught `21 / 36` positives (`TP=21, FP=31, FN=15, TN=805`) → Accuracy `0.9472`, Precision `0.4038`, Recall `0.5833`, F1 `0.4773`, ROC-AUC `0.7727` (also **BLOCKED**).

---

## 4. Decision & Remediation Scope
- **Decision:** **BLOCKED** for zero-shot standalone ML (`F1 = 0.0000`, `Recall = 0.0000`). No threshold hack or test-set tuning was applied (audit-first rule preserved).
- **Operational Mitigation Required:** Production deployment relies on the **Hybrid Risk Fusion Engine** (`rule_score` + `IsolationForest anomaly_score` + `cal_lgb_prob`) and requires **either** representative dormant examples in training **or** calibrated out-of-distribution anomaly routing for unseen typologies (`dormant_reactivation` must not rely on a threshold tuned solely on multi-tx burst fraud).
