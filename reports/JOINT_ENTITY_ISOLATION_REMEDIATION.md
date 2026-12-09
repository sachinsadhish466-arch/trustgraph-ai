# TRUSTGRAPH AI — Phase 1: Joint Entity Isolation Remediation Report

**Audit & Remediation Date:** 2026-12-09  
**Git Baseline:** Branch `main` @ `eda7524b0b42e85b51ee73f45681fdc0466ffb45`  
**Phase 1 Final Decision:** **BLOCKED** *(on unmodified synthetic datasets due to giant legitimate connected components leaving non-viable single-class/empty splits; Splitter Algorithm & All 7 Regression Suites Tests A–J **PASS** with `0` overlap)*

---

## 1. Original Defect & Root Cause

### Defect Reproduced (Before Remediation)
In [generator_and_validation_audit.py](file:///d:/Banking_project/ml/evaluation/generator_and_validation_audit.py), `unseen_entity_holdouts` used `sklearn.model_selection.GroupShuffleSplit` grouped solely on primary entity column (`sender_account_token` for Banking, `claimant_token` for Insurance, `applicant_token` for Lending).

Reproducing that split directly (`seed=42`, `25%` test + `25%` val) produced exact cross-partition overlaps:

| Domain | Group Key | Primary Key Overlap | Secondary Overlaps Across Splits (`Train+Val vs Test All` / `Fraud`) |
|---|---|---|---|
| **Banking** (`N=5,000`) | `sender_account_token` | `0` | `receiver_account_token`: **`448` (`44` fraud)** · `device_token`: **`145` (`18` fraud)** · `ip_token`: **`187` (`18` fraud)** · Cross-role `account`: **`511`** (`max=500` pairwise) |
| **Insurance** (`N=2,600`) | `claimant_token` | `0` | `provider_token`: **`124` (`19` fraud)** · `agent_token`: **`92` (`15` fraud)** · `payment_account_token`: **`31` (`11` fraud)** |
| **Lending** (`N=2,600`) | `applicant_token` | `0` | `device_token`: **`131` (`16` fraud)** · `bank_account_token`: **`63` (`18` fraud)** · `introducer_token`: **`82` (`14` fraud)** |
| **Hard Banking** (`N=4,000`) | `sender_account_token` | `0` | `receiver_account_token`: **`379` (`19` fraud)** · `device_token`: **`326` (`21` fraud)** · `ip_token`: **`247` (`42` fraud)** · Cross-role `account`: **`428`** |

### Root Cause
1. Grouping by a single column ignores secondary & multi-hop relationships (shared mule hubs, shared devices, shared IPs, shared bank/payout accounts, collusive introducers/providers).
2. `GroupShuffleSplit` shuffled individual senders *across* the 60-day timeline, violating the chronological split-disjoint fraud pools in [generators.py](file:///d:/Banking_project/database/seed/generators.py) and re-introducing shared fraud hubs between Train, Validation, and Test.

---

## 2. Joint Entity Isolation Algorithm Implemented

Implemented in [entity_isolation.py](file:///d:/Banking_project/ml/evaluation/entity_isolation.py) (`compute_joint_connected_components`, `compute_overlap_matrix`, `split_by_joint_entity_components`) and wired into `unseen_entity_holdouts` inside [generator_and_validation_audit.py](file:///d:/Banking_project/ml/evaluation/generator_and_validation_audit.py):
1. **Disjoint-Set (Union-Find) Graph Grouping:** Unifies records across all enforced `(namespace, column)` pairs simultaneously using path compression & union-by-rank:
   - Banking: `("account", "sender_account_token")`, `("account", "receiver_account_token")`, `("device", "device_token")`, `("ip", "ip_token")` (same `"account"` namespace enforces **cross-role account isolation**!).
   - Insurance: `("claimant", "claimant_token")`, `("provider", "provider_token")`, `("agent", "agent_token")`, `("payment", "payment_account_token")`.
   - Lending: `("applicant", "applicant_token")`, `("device", "device_token")`, `("bank", "bank_account_token")`, `("introducer", "introducer_token")`.
2. **Null/Missing Safety:** `None`, `NaN`, and blank/whitespace strings are explicitly skipped so missing identifiers never merge unrelated rows.
3. **Zero Label/Prediction Contamination:** Component construction and greedy target-deficit assignment use ONLY component sizes and a deterministic `seed` permutation — zero fraud labels, predictions, or metrics are read when constructing partitions.
4. **Fail-Closed Partition Viability Check:** Independently computes `compute_overlap_matrix` and verifies both `max_cross_partition_overlap == 0`, `component_split_violations == 0`, AND `pos > 0 and neg > 0` in all 3 partitions. If any partition is single-class or empty, marks `status = "BLOCKED"` cleanly without relaxing isolation.

---

## 3. Independent Before-vs-After Overlap & Impact Comparison

Raw machine outputs: [ENTITY_SPLIT_OVERLAP_MATRIX.json](file:///d:/Banking_project/reports/ENTITY_SPLIT_OVERLAP_MATRIX.json) · [ENTITY_SPLIT_SAMPLE_DISTRIBUTION.json](file:///d:/Banking_project/reports/ENTITY_SPLIT_SAMPLE_DISTRIBUTION.json)

| Dataset (Total N) | Components (# / Largest) | Before Max Cross-Partition Overlap | After Max Cross-Partition Overlap | Before Split Sizes (Train / Val / Test) | After Joint Component Split Sizes (Train / Val / Test) | Viability Status |
|---|---|---:|---:|---|---|---|
| **Banking** (`5,000`) | `4` / `4,200` (`0` fraud in giant legit comp) | `500` | **`0`** | `2749` (`14.19%`) / `1001` (`15.98%`) / `1250` (`20.00%`) | `4200` (`0.00%` pos) / `466` (`100.00%` pos) / `334` (`100.00%` pos) | **BLOCKED** |
| **Insurance** (`2,600`) | `4` / `2,132` (`0` fraud in giant legit comp) | `124` | **`0`** | `1488` (`18.35%`) / `481` (`16.63%`) / `631` (`18.23%`) | `2132` (`0.00%` pos) / `267` (`100.00%` pos) / `201` (`100.00%` pos) | **BLOCKED** |
| **Lending** (`2,600`) | `158` / `1,991` (`0` fraud in giant legit comp) | `131` | **`0`** | `1457` (`15.44%`) / `493` (`17.85%`) / `650` (`15.85%`) | `1991` (`0.00%` pos) / `305` (`77.05%` pos) / `304` (`59.54%` pos) | **BLOCKED** |
| **Hard Banking** (`4,000`) | `1` / `4,000` (`640` fraud merged w/ legit) | `418` | **`0`** | `2304` (`16.97%`) / `727` (`17.06%`) / `969` (`12.90%`) | `4000` (`16.00%` pos) / `0` / `0` | **BLOCKED** |

- **Why Blocked?** Because `generate_banking_dataset` (`600` legit accounts linked via `5` random peers + shared modulo `450` devices / `300` IPs + noise) forms **one single `4,200`-row giant connected component** containing `100%` of legitimate records, while fraud rings sit in `3` disconnected components (`466`, `178`, `156`). Keeping connected components intact while enforcing `0` overlap leaves `Val` and `Test` with `0` legitimate rows (`100%` positive)! We explicitly preserved zero-overlap isolation (`0` excluded rows, `0` component splits) and marked the benchmark **BLOCKED** per Section 6 & Section 9 rather than relaxing entity isolation.
- **Chronological 60/20/20 Preserved:** Original `run_leakage_audit()` continues to verify **`fraud_entity_overlap = 0`** across all 12 audited entity columns (`chronological_60_20_20_fraud_overlap`).

---

## 4. Exact Commands, Test Results & Remaining Limitations

- Audit Command: `.\.venv\Scripts\python.exe -m scripts.run_phase1_entity_isolation_audit` (`exit=0`)
- Phase 1 Unit Suite: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_joint_entity_isolation.py -v` → **`7 passed in 1.62s`** (Tests A–J)
- Full Regression Suite (`BypassSandbox: true`): `.\.venv\Scripts\python.exe -m pytest -v` → **`37 passed, 40 warnings in 46.02s`** (0 failed, 0 skipped)

**Remaining Limitation Requiring Phase 2 Remediation (Out of Scope for Phase 1):** Synthetic legitimate generators must partition benign accounts, devices, IPs, providers, and bank accounts into multiple realistic regional/institutional sub-communities (at least 10+ independent legitimate connected components) so strict `0`-overlap connected-component splits contain both legitimate and fraudulent classes across `train`, `val`, and `test`.
