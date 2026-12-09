# IBM AMLSim Generalisation & Recall Investigation Report (Task 3)

## 1. Root-Cause Investigation of Previous 64.80% Recall / 78.14% F1
1. **Validation-Set Topology Mismatch**: Previously, validation used `20K_fanin200` (`4.77%` positive rate, zero cycle fraud), whereas test evaluated on `20K_fanin200cycle200` (`9.02%` positive rate, combined fan-in + cycle rings). Threshold tuning on a single-topology validation slice chose `0.85`, trading recall (`64.80%`) for `98.40%` precision.
2. **Missing Multi-Hop Cycle & Temporal Flow Signals**: Earlier features stopped at 2–3 hop cycles, whereas AMLSim cycles span up to 5–6 hops (`cycle_2_6_flag`, `shortest_cycle_len`), accompanied by pass-through balance symmetry (`pass_through_balance`), temporal dispersion (`in_time_std`, `out_time_std`, `mid_time_gap`), clustering/triangles, and neighbor degree concentration (`nbr_max_deg`, `nbr_mean_deg`).
3. **Remediation Design (Zero Test Leakage)**: Stratified 80/20 train/val strictly inside `20K_cycle200` + `20K_fanin200` (`32,000` train / `8,000` val covering BOTH topologies), while keeping `20K_fanin200cycle200` (`20,000` nodes) **100% untouched** until final evaluation.

## 2. Cross-Network Unseen Graph Results (`20K_fanin200cycle200`, N=20,000)
- **Promotion Gate Status (`lightgbm_graph_enhanced`)**: **BLOCKED** (Recall 0.7583 is below 0.80)

| Model | Threshold (Val) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | Brier | Confusion Matrix (TN/FP/FN/TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `logistic_regression` | 0.85 | 0.9684 | 0.8742 | 0.7589 | 0.8125 | 0.9580 | 0.8736 | 0.0108 | 0.0505 | 17999/197/435/1369 |
| `random_forest` | 0.71 | 0.9737 | 0.9699 | 0.7312 | 0.8338 | 0.9682 | 0.8930 | 0.0023 | 0.0329 | 18155/41/485/1319 |
| `lightgbm_tabular_only` | 0.80 | 0.9637 | 0.9599 | 0.6242 | 0.7565 | 0.9203 | 0.8008 | 0.0026 | 0.0533 | 18149/47/678/1126 |
| `xgboost_graph_enhanced` | 0.79 | 0.9750 | 0.9677 | 0.7483 | 0.8440 | 0.9673 | 0.8946 | 0.0025 | 0.0270 | 18151/45/454/1350 |
| `lightgbm_graph_enhanced` | 0.73 | 0.9757 | 0.9647 | 0.7583 | 0.8492 | 0.9641 | 0.8912 | 0.0027 | 0.0238 | 18146/50/436/1368 |
| `lightgbm_resampled_calibrated` | 0.41 | 0.9752 | 0.9396 | 0.7755 | 0.8497 | 0.9651 | 0.8798 | 0.0049 | 0.0215 | 18106/90/405/1399 |
| `hybrid_graph_calibrated` | 0.29 | 0.9758 | 0.9635 | 0.7605 | 0.8501 | 0.9662 | 0.8813 | 0.0029 | 0.0215 | 18144/52/432/1372 |

## 3. Operational Investigation Capacity & Scenario Breakdown
| Alert Queue Budget | Alerts Count | Precision@K | Recall@Capacity |
|---|---:|---:|---:|
| `top_5pct` | 1000 | 1.0000 | 0.5543 |
| `top_10pct` | 2000 | 0.7505 | 0.8320 |
| `top_15pct` | 3000 | 0.5320 | 0.8847 |
| `top_20pct` | 4000 | 0.4125 | 0.9146 |

### Scenario & Structural-Role Breakdown
- **Cycle200 Validation Holdout**: Recall = 0.7831, Precision = 0.9427
- **FanIn200 Validation Holdout**: Recall = 0.7330, Precision = 0.9459
- **Unseen Mixed Test (`fraudStep >= 0` Hub/Trigger Nodes, N=898)**: Recall = 1.0000
- **Unseen Mixed Test (`fraudStep == -1` Ring Participant Nodes, N=906)**: Recall = 0.5188
- **Temporal Cutoff Shift (`step<=90` -> `step<=120` -> `step=149`, disjoint nodes)**: Accuracy = 0.9663, Precision = 0.9129, Recall = 0.6827, F1 = 0.7812, ROC-AUC = 0.9150

### Diagnostic Plots Generated
- `reports\plots\amlsim_pr_curve.png`
- `reports\plots\amlsim_threshold_recall.png`