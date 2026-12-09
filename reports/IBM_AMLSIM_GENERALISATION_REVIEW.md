# IBM AMLSim Generalisation — Independent Technical Review

**Review Date:** 2026-12-09  
**Dataset:** Official `IBM/AMLSim` pre-built scenarios (`20K_cycle200`, `20K_fanin200`, `20K_fanin200cycle200`; `20,000` nodes each)  
**Mandated Promotion Status:** **BLOCKED** (Precision `93.96%–96.47%` and F1 `84.92%–85.01%` pass `>=80%`, Accuracy `97.52%–97.58%` passes `>85%`, but **Recall `75.83%–77.55%` remains below mandatory `80.00%`**)

---

## 1. Investigation of Key Questions (Section 4 Checklist)

### A. Are Graph Features Free of Direct/Indirect Label Leakage & Unseen Test Contamination?
- **Label Columns Excluded:** Verified `nodeid`, `isFraud`, and simulation trigger step **`fraudStep`** are completely excluded from features (`drop_raw` + `nodes[["nodeid", "init_balance"]]`).
- **Unseen Test Network Integrity:** `20K_fanin200cycle200` (`N=20,000`, `1,804` fraud nodes = `9.02%`) is **100% separate and untouched** during training, resampling, Isotonic calibration, and validation threshold tuning (`32,000` train + `8,000` val come exclusively from `20K_cycle200` + `20K_fanin200`).
- **Audited Subtle Critique (Transductive Train-Val + Giant SCC):**
  1. Within the training/validation pool (`20K_cycle200` and `20K_fanin200`), graph features were extracted per scenario graph *prior* to the `80/20` `StratifiedShuffleSplit` (transductive between train & val, though strictly zero leakage into the test graph `20K_fanin200cycle200`).
  2. Verified from `model_integrity_diagnostics.json` that **`scc_size` averages `~19,758` for fraud and `~19,590` for non-fraud**, meaning almost all nodes sit inside one giant SCC; hence `scc_size` contributes minimal leakage or gain, whereas degree symmetry, pass-through ratio, and shortest directed cycle length provide real structural lift.

### B. Do Timestamps & Partial-History Cutoffs Matter?
- **Confirmed Defect/Limitation When Enforcing Strict Temporal Cutoffs:** Running `lightgbm_graph_enhanced` statically (`time = 1..149`) achieves **`Acc = 0.9757`, `P = 0.9647`, `R = 0.7583`, `F1 = 0.8492`, `ROC-AUC = 0.9641`** (`TN=18,146 / FP=50 / FN=436 / TP=1,368`).
- Under strict **early-to-late temporal cutoff (`step<=90` train -> `step<=120` val -> `step=149` disjoint test nodes, `N=4,000`, `353` pos)**, performance drops to **`Acc = 0.9663`, `P = 0.9129`, `R = 0.6827`, `F1 = 0.7812`, `ROC-AUC = 0.9150`** (`TN=3,624 / FP=23 / FN=112 / TP=241`). Real-time mid-stream AML inference therefore scores lower than end-of-horizon graph snapshots!

### C. Why Are Low-Signal Ring Participants Missed (`51.88%` Recall) While Hubs Achieve `100.00%` Recall?
- In AMLSim, **`fraudStep >= 0` (`N=898` in mixed test)** denotes primary cycle/fan-in trigger & aggregator hubs (`in_degree` & burst volume high -> **`100.00%` recall**).
- **`fraudStep == -1` (`N=906`)** marks peripheral sender/relay ring members whose individual degree (`~5–8`) and transaction amounts overlap normal accounts (`non-fraud mean in_degree = 5.29`, max `122`). Pure 1-hop node-aggregate features cannot distinguish peripheral relays from benign peers without 2–3 hop inductive GNN message passing or sequence-level motif embeddings.

### D. Exact Verification of 10% Investigation-Capacity Arithmetic
- Verified in `independent_model_integrity_audit.py`:
  - `k = int(20,000 * 0.10) = 2,000` alerts
  - `Precision@K = 0.7505` → `round(2000 * 0.7505) = 1,501` true fraud nodes inside the top 2,000 ranked scores
  - `Recall@Capacity = 1501 / 1804 = 0.8320` (**`exact_match: true`**)
  - Note: Threshold-based LightGBM got `75.83%` recall at `threshold = 0.73` (`1,418` alerts = `7.1%` queue); expanding alert capacity to `10%` (`2,000` accounts) lifts recall to `83.20%`, confirming genuine ranking power (`PR-AUC = 0.8912`) — though **we do NOT adjust thresholds on test data to pass the gate (`BLOCKED` stands)**.

---

## 2. Topology & Comparison Summary
- **Tabular-Only LightGBM:** `95.99%` Prec, `62.42%` Rec, `75.65%` F1 (`ROC-AUC 0.9203`) — clearly inferior to graph-enhanced (`+13.41%` recall).
- **Resampled + Calibrated LightGBM (train-only resampling):** `93.96%` Prec, **`77.55%` Rec**, `84.97%` F1 (`ROC-AUC 0.9651`).
- **Final Decision:** **BLOCKED** for autonomous gate promotion (`Recall < 80%`). Safe for **investigative ranking/advisory prioritization research only**.
