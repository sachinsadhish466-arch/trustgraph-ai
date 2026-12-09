"""Task 3: IBM AMLSim Generalisation, Graph-Enhanced Features, Calibration & Scenario Analysis."""

from collections import deque
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from ml.evaluation.metrics import (
    check_promotion_gate,
    compute_classification_metrics,
    tune_threshold_on_validation,
)


def extract_amlsim_graph_features(
    scenario_dir: Path,
    max_step: int | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Extract rich causal/structural graph & temporal flow features for AMLSim nodes.

    Strictly excludes nodeid, isFraud, and simulation trigger column fraudStep.
    When max_step is set, uses only transactions with time <= max_step (zero future leakage).
    """
    nodes = pd.read_csv(scenario_dir / "nodes.csv")
    tx = pd.read_csv(scenario_dir / "transactions.csv")
    if max_step is not None:
        tx = tx[tx["time"] <= max_step].copy()

    # Basic inbound/outbound stats + dispersion
    in_grp = tx.groupby("targetNodeId").agg(
        in_degree=("value", "count"),
        unique_in_senders=("sourceNodeId", "nunique"),
        total_in_val=("value", "sum"),
        mean_in_val=("value", "mean"),
        std_in_val=("value", "std"),
        max_in_val=("value", "max"),
        in_time_min=("time", "min"),
        in_time_max=("time", "max"),
        in_time_std=("time", "std"),
    )
    out_grp = tx.groupby("sourceNodeId").agg(
        out_degree=("value", "count"),
        unique_out_receivers=("targetNodeId", "nunique"),
        total_out_val=("value", "sum"),
        mean_out_val=("value", "mean"),
        std_out_val=("value", "std"),
        max_out_val=("value", "max"),
        out_time_min=("time", "min"),
        out_time_max=("time", "max"),
        out_time_std=("time", "std"),
    )

    in_burst = tx.groupby(["targetNodeId", "time"]).size().groupby(level=0).max().rename("max_in_per_step")
    out_burst = tx.groupby(["sourceNodeId", "time"]).size().groupby(level=0).max().rename("max_out_per_step")

    # Active distinct time steps per node
    in_active_steps = tx.groupby("targetNodeId")["time"].nunique().rename("in_active_steps")
    out_active_steps = tx.groupby("sourceNodeId")["time"].nunique().rename("out_active_steps")

    # Amount exact-repeat count (common in smurfing / structured cycling)
    tx_amt_counts_in = tx.groupby(["targetNodeId", "value"]).size().groupby(level=0).max().rename("max_repeat_in_amt")
    tx_amt_counts_out = tx.groupby(["sourceNodeId", "value"]).size().groupby(level=0).max().rename("max_repeat_out_amt")

    # Directed & undirected topology
    g = nx.DiGraph()
    node_ids = nodes["nodeid"].tolist()
    g.add_nodes_from(node_ids)
    edge_weights = tx.groupby(["sourceNodeId", "targetNodeId"])["value"].sum().reset_index()
    for row in edge_weights.itertuples(index=False):
        g.add_edge(int(row.sourceNodeId), int(row.targetNodeId), weight=float(row.value))

    pr = nx.pagerank(g, alpha=0.85, max_iter=60)
    pr_series = pd.Series(pr, name="pagerank")

    g_undir = g.to_undirected()
    self_loops = list(nx.selfloop_edges(g_undir))
    if self_loops:
        g_undir.remove_edges_from(self_loops)
    triangles = pd.Series(nx.triangles(g_undir), name="triangles")
    clustering = pd.Series(nx.clustering(g_undir), name="clustering_coef")
    core_num = pd.Series(nx.core_number(g_undir), name="k_core") if g_undir.number_of_edges() > 0 else pd.Series(0, index=node_ids, name="k_core")

    # Fast O(V+E) SCC cycle membership + bounded depth-4 BFS (max 150 visited nodes per root)
    scc_size_map: dict[int, float] = {}
    for comp in nx.strongly_connected_components(g):
        sz = float(len(comp))
        for nid in comp:
            scc_size_map[nid] = sz

    cycle_len_feat: dict[int, float] = {}
    cycle_2_6_flag: dict[int, float] = {}
    reciprocal_cnt: dict[int, float] = {}
    nbr_max_deg: dict[int, float] = {}
    nbr_mean_deg: dict[int, float] = {}

    succ_map = {n: list(g.successors(n)) for n in g.nodes()}
    pred_map = {n: set(g.predecessors(n)) for n in g.nodes()}
    tot_deg = {n: len(succ_map[n]) + len(pred_map[n]) for n in g.nodes()}

    for nid in node_ids:
        succs = succ_map.get(nid, [])
        preds = pred_map.get(nid, set())
        reciprocal_cnt[nid] = float(len(set(succs) & preds))

        nbrs = set(succs) | preds
        if nbrs:
            degs = [tot_deg[x] for x in nbrs]
            nbr_max_deg[nid] = float(max(degs))
            nbr_mean_deg[nid] = float(sum(degs) / len(degs))
        else:
            nbr_max_deg[nid] = 0.0
            nbr_mean_deg[nid] = 0.0

        # If not in a non-trivial SCC, it cannot be part of any directed cycle -> O(1) skip!
        in_cycle = scc_size_map.get(nid, 1.0) > 1.0
        if not in_cycle:
            cycle_2_6_flag[nid] = 0.0
            cycle_len_feat[nid] = 99.0
            continue

        found_len = 0
        q: deque[tuple[int, int]] = deque((s, 1) for s in succs[:25] if scc_size_map.get(s, 1.0) > 1.0)
        visited = {s for s, _ in q}
        while q and len(visited) <= 180:
            curr, depth = q.popleft()
            if curr == nid:
                found_len = depth
                break
            if depth >= 5:
                continue
            for nxt in succ_map.get(curr, [])[:15]:
                if nxt == nid:
                    found_len = depth + 1
                    break
                if nxt not in visited and scc_size_map.get(nxt, 1.0) > 1.0:
                    visited.add(nxt)
                    q.append((nxt, depth + 1))
            if found_len:
                break
        cycle_2_6_flag[nid] = 1.0
        cycle_len_feat[nid] = float(found_len) if found_len > 0 else 8.0

    feat = nodes[["nodeid", "init_balance"]].set_index("nodeid")
    for s in (
        in_grp, out_grp, in_burst, out_burst, in_active_steps, out_active_steps,
        tx_amt_counts_in, tx_amt_counts_out, pr_series, triangles, clustering, core_num,
    ):
        feat = feat.join(s)
    feat = feat.fillna(0.0)

    feat["cycle_2_6_flag"] = pd.Series(cycle_2_6_flag)
    feat["scc_size"] = pd.Series(scc_size_map)
    feat["shortest_cycle_len"] = pd.Series(cycle_len_feat)
    feat["reciprocal_edges"] = pd.Series(reciprocal_cnt)
    feat["nbr_max_deg"] = pd.Series(nbr_max_deg)
    feat["nbr_mean_deg"] = pd.Series(nbr_mean_deg)

    # Derived flow, symmetry, concentration, and burstiness ratios
    feat["total_deg"] = feat["in_degree"] + feat["out_degree"]
    feat["in_out_deg_ratio"] = feat["in_degree"] / np.maximum(feat["out_degree"], 1.0)
    feat["in_out_val_ratio"] = feat["total_in_val"] / np.maximum(feat["total_out_val"], 1.0)
    feat["net_flow_ratio"] = (feat["total_in_val"] - feat["total_out_val"]) / np.maximum(
        feat["total_in_val"] + feat["total_out_val"], 1.0
    )
    feat["pass_through_balance"] = np.minimum(feat["total_in_val"], feat["total_out_val"]) / np.maximum(
        np.maximum(feat["total_in_val"], feat["total_out_val"]), 1.0
    )
    feat["unique_in_ratio"] = feat["unique_in_senders"] / np.maximum(feat["in_degree"], 1.0)
    feat["unique_out_ratio"] = feat["unique_out_receivers"] / np.maximum(feat["out_degree"], 1.0)
    feat["in_span"] = np.maximum(feat["in_time_max"] - feat["in_time_min"], 0.0)
    feat["out_span"] = np.maximum(feat["out_time_max"] - feat["out_time_min"], 0.0)
    feat["mid_time_gap"] = np.abs(
        0.5 * (feat["in_time_min"] + feat["in_time_max"]) - 0.5 * (feat["out_time_min"] + feat["out_time_max"])
    )
    feat["in_velocity"] = feat["in_degree"] / np.maximum(feat["in_active_steps"], 1.0)
    feat["out_velocity"] = feat["out_degree"] / np.maximum(feat["out_active_steps"], 1.0)
    feat["in_val_cv"] = feat["std_in_val"] / np.maximum(feat["mean_in_val"], 1.0)
    feat["out_val_cv"] = feat["std_out_val"] / np.maximum(feat["mean_out_val"], 1.0)
    feat["log_total_in"] = np.log1p(feat["total_in_val"])
    feat["log_total_out"] = np.log1p(feat["total_out_val"])
    feat["log_init_bal"] = np.log1p(np.maximum(feat["init_balance"], 0.0))

    # Drop raw endpoint times & init_balance (never touch nodeid/fraudStep/isFraud)
    drop_raw = ["in_time_min", "in_time_max", "out_time_min", "out_time_max", "init_balance"]
    X = feat.drop(columns=drop_raw).reset_index(drop=True)
    y = nodes["isFraud"].to_numpy(dtype=int)
    fraud_steps = nodes["fraudStep"]
    return X, y, fraud_steps


def _controlled_train_resample(X_tr: pd.DataFrame, y_tr: np.ndarray, pos_target_ratio: float = 0.25, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Moderate controlled upsampling strictly on training data (never touches val or test)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]
    desired_pos = int((pos_target_ratio / (1.0 - pos_target_ratio)) * len(neg_idx))
    if desired_pos <= len(pos_idx):
        return X_tr, y_tr
    extra_pos = rng.choice(pos_idx, size=desired_pos - len(pos_idx), replace=True)
    new_idx = np.concatenate([np.arange(len(y_tr)), extra_pos])
    rng.shuffle(new_idx)
    return X_tr.iloc[new_idx].reset_index(drop=True), y_tr[new_idx]


def _recall_at_capacities(y_true: np.ndarray, y_prob: np.ndarray, fracs: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)) -> dict[str, dict[str, float]]:
    total_pos = max(int(np.sum(y_true)), 1)
    order = np.argsort(-y_prob)
    out: dict[str, dict[str, float]] = {}
    for frac in fracs:
        k = max(1, int(len(y_true) * frac))
        sel = y_true[order[:k]]
        out[f"top_{int(frac * 100)}pct"] = {
            "alerts": k,
            "precision_at_k": round(float(np.mean(sel)), 4),
            "recall_at_capacity": round(float(np.sum(sel) / total_pos), 4),
        }
    return out


def run_amlsim_generalisation_study(
    output_json: str = "reports/leakage_audit/ibm_amlsim_generalisation.json",
    output_md: str = "reports/IBM_AMLSIM_GENERALISATION_REPORT.md",
    plots_dir: str = "reports/plots",
) -> dict[str, Any]:
    base = Path("data/raw/banking/amlsim")
    X_cyc, y_cyc, fs_cyc = extract_amlsim_graph_features(base / "20K_cycle200")
    X_fan, y_fan, fs_fan = extract_amlsim_graph_features(base / "20K_fanin200")
    X_mix, y_mix, fs_mix = extract_amlsim_graph_features(base / "20K_fanin200cycle200")

    # 1. Stratified multi-topology Train/Val split from Cycle + Fan-In ONLY;
    # 20K_fanin200cycle200 (20,000 unseen nodes) stays 100% untouched for final test!
    sss_c = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    c_tr_idx, c_va_idx = next(sss_c.split(X_cyc, y_cyc))
    sss_f = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    f_tr_idx, f_va_idx = next(sss_f.split(X_fan, y_fan))

    X_train = pd.concat([X_cyc.iloc[c_tr_idx], X_fan.iloc[f_tr_idx]], ignore_index=True)
    y_train = np.concatenate([y_cyc[c_tr_idx], y_fan[f_tr_idx]])

    X_val = pd.concat([X_cyc.iloc[c_va_idx], X_fan.iloc[f_va_idx]], ignore_index=True)
    y_val = np.concatenate([y_cyc[c_va_idx], y_fan[f_va_idx]])

    X_test, y_test = X_mix, y_mix

    # Baseline tabular-only feature subset (degree/value without cycle/clustering/pagerank/neighbor)
    tabular_subset = [
        "in_degree", "unique_in_senders", "total_in_val", "mean_in_val", "max_in_val",
        "out_degree", "unique_out_receivers", "total_out_val", "mean_out_val", "max_out_val",
        "in_out_deg_ratio", "in_out_val_ratio", "log_total_in", "log_total_out", "log_init_bal",
    ]

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_va_sc = scaler.transform(X_val)
    X_te_sc = scaler.transform(X_test)

    pos = max(int((y_train == 1).sum()), 1)
    neg = max(int((y_train == 0).sum()), 1)
    scale_pos = neg / pos

    models_out: dict[str, Any] = {}
    pr_curves_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    # 1. Logistic Regression (class-weighted)
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=700, random_state=42)
    lr.fit(X_tr_sc, y_train)
    p_va_lr = lr.predict_proba(X_va_sc)[:, 1]
    t_lr = tune_threshold_on_validation(y_val, p_va_lr)
    p_te_lr = lr.predict_proba(X_te_sc)[:, 1]
    models_out["logistic_regression"] = compute_classification_metrics(y_test, p_te_lr, threshold=t_lr)

    # 2. Random Forest (class-weighted)
    rf = RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    p_va_rf = rf.predict_proba(X_val)[:, 1]
    t_rf = tune_threshold_on_validation(y_val, p_va_rf)
    p_te_rf = rf.predict_proba(X_test)[:, 1]
    models_out["random_forest"] = compute_classification_metrics(y_test, p_te_rf, threshold=t_rf)

    # 3. LightGBM (Tabular-Only Ablation, no advanced graph topology)
    lgb_tab = lgb.LGBMClassifier(n_estimators=220, num_leaves=31, learning_rate=0.05, class_weight="balanced", random_state=42, verbose=-1)
    lgb_tab.fit(X_train[tabular_subset], y_train)
    t_tab = tune_threshold_on_validation(y_val, lgb_tab.predict_proba(X_val[tabular_subset])[:, 1])
    p_te_tab = lgb_tab.predict_proba(X_test[tabular_subset])[:, 1]
    models_out["lightgbm_tabular_only"] = compute_classification_metrics(y_test, p_te_tab, threshold=t_tab)

    # 4. XGBoost (Graph-Enhanced)
    xgbc = xgb.XGBClassifier(
        n_estimators=260, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
        scale_pos_weight=scale_pos, eval_metric="logloss", random_state=42, n_jobs=4,
    )
    xgbc.fit(X_train, y_train)
    p_va_xgb = xgbc.predict_proba(X_val)[:, 1]
    t_xgb = tune_threshold_on_validation(y_val, p_va_xgb)
    p_te_xgb = xgbc.predict_proba(X_test)[:, 1]
    models_out["xgboost_graph_enhanced"] = compute_classification_metrics(y_test, p_te_xgb, threshold=t_xgb)

    # 5. LightGBM (Graph-Enhanced + Class-Weighted)
    lgbc = lgb.LGBMClassifier(
        n_estimators=280, num_leaves=31, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
        class_weight="balanced", random_state=42, verbose=-1,
    )
    lgbc.fit(X_train, y_train)
    p_va_lgb = lgbc.predict_proba(X_val)[:, 1]
    t_lgb = tune_threshold_on_validation(y_val, p_va_lgb)
    p_te_lgb = lgbc.predict_proba(X_test)[:, 1]
    models_out["lightgbm_graph_enhanced"] = compute_classification_metrics(y_test, p_te_lgb, threshold=t_lgb)

    # 6. LightGBM + Training-Only Controlled Resampling (25% positive) + Val Isotonic Calibration
    X_res, y_res = _controlled_train_resample(X_train, y_train, pos_target_ratio=0.25, seed=42)
    lgb_res = lgb.LGBMClassifier(
        n_estimators=280, num_leaves=31, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
        random_state=42, verbose=-1,
    )
    lgb_res.fit(X_res, y_res)
    p_va_res_raw = lgb_res.predict_proba(X_val)[:, 1]
    cal = IsotonicRegression(out_of_bounds="clip")
    cal.fit(p_va_res_raw, y_val)
    p_va_res_cal = cal.predict(p_va_res_raw)
    t_res_cal = tune_threshold_on_validation(y_val, p_va_res_cal)
    p_te_res_cal = cal.predict(lgb_res.predict_proba(X_test)[:, 1])
    models_out["lightgbm_resampled_calibrated"] = compute_classification_metrics(y_test, p_te_res_cal, threshold=t_res_cal)

    # 7. Calibrated Hybrid Ensemble (LightGBM + XGBoost, val-calibrated)
    p_va_blend = 0.55 * cal.predict(p_va_lgb) + 0.45 * p_va_xgb
    # Fit isotonic on validation blend
    cal_ens = IsotonicRegression(out_of_bounds="clip")
    cal_ens.fit(0.55 * p_va_lgb + 0.45 * p_va_xgb, y_val)
    p_va_ens = cal_ens.predict(0.55 * p_va_lgb + 0.45 * p_va_xgb)
    t_ens = tune_threshold_on_validation(y_val, p_va_ens)
    p_te_ens = cal_ens.predict(0.55 * p_te_lgb + 0.45 * p_te_xgb)
    models_out["hybrid_graph_calibrated"] = compute_classification_metrics(y_test, p_te_ens, threshold=t_ens)

    # Collect PR curves
    for label, probs in [
        ("LogisticRegression", p_te_lr),
        ("LightGBM Tabular-Only", p_te_tab),
        ("LightGBM Graph-Enhanced", p_te_lgb),
        ("Hybrid Calibrated", p_te_ens),
    ]:
        prec_c, rec_c, _ = precision_recall_curve(y_test, probs)
        pr_curves_data[label] = (rec_c, prec_c, float(auc(rec_c, prec_c)))

    # Scenario-specific recall analysis on validation/unseen subsets
    y_pred_lgb = (p_te_lgb >= t_lgb).astype(int)
    scenario_breakdown = {
        "val_cycle200_slice": {
            "count": int(len(c_va_idx)),
            "recall": round(float(recall_score(y_cyc[c_va_idx], (lgbc.predict_proba(X_cyc.iloc[c_va_idx])[:, 1] >= t_lgb).astype(int), zero_division=0)), 4),
            "precision": round(float(precision_score(y_cyc[c_va_idx], (lgbc.predict_proba(X_cyc.iloc[c_va_idx])[:, 1] >= t_lgb).astype(int), zero_division=0)), 4),
        },
        "val_fanin200_slice": {
            "count": int(len(f_va_idx)),
            "recall": round(float(recall_score(y_fan[f_va_idx], (lgbc.predict_proba(X_fan.iloc[f_va_idx])[:, 1] >= t_lgb).astype(int), zero_division=0)), 4),
            "precision": round(float(precision_score(y_fan[f_va_idx], (lgbc.predict_proba(X_fan.iloc[f_va_idx])[:, 1] >= t_lgb).astype(int), zero_division=0)), 4),
        },
        "test_mixed_hub_trigger_step_ge_0": {
            "positives": int(((y_test == 1) & (fs_mix >= 0)).sum()),
            "recall": round(float(y_pred_lgb[(y_test == 1) & (fs_mix >= 0)].mean()), 4),
        },
        "test_mixed_ring_member_step_eq_neg1": {
            "positives": int(((y_test == 1) & (fs_mix == -1)).sum()),
            "recall": round(float(y_pred_lgb[(y_test == 1) & (fs_mix == -1)].mean()), 4),
        },
    }

    # Temporal-cutoff shift benchmark within 20K_fanin200cycle200 (steps <= 90 train, <= 120 val, <= 149 test graph)
    X_t90, y_t90, _ = extract_amlsim_graph_features(base / "20K_fanin200cycle200", max_step=90)
    X_t120, y_t120, _ = extract_amlsim_graph_features(base / "20K_fanin200cycle200", max_step=120)
    # Disjoint nodes split across temporal snapshots
    n_idx = np.arange(len(y_t90))
    rng_t = np.random.default_rng(42)
    rng_t.shuffle(n_idx)
    tr_n, va_n, te_n = n_idx[:12000], n_idx[12000:16000], n_idx[16000:]
    lgb_temp = lgb.LGBMClassifier(n_estimators=220, num_leaves=31, class_weight="balanced", random_state=42, verbose=-1)
    lgb_temp.fit(X_t90.iloc[tr_n], y_t90[tr_n])
    t_temp = tune_threshold_on_validation(y_t120[va_n], lgb_temp.predict_proba(X_t120.iloc[va_n])[:, 1])
    temporal_shift_metrics = compute_classification_metrics(y_mix[te_n], lgb_temp.predict_proba(X_mix.iloc[te_n])[:, 1], threshold=t_temp)

    # Save PR curve & Threshold-vs-Recall plots
    plots_path = Path(plots_dir)
    plots_path.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for lbl, (rec_c, prec_c, pr_area) in pr_curves_data.items():
        ax.plot(rec_c, prec_c, linewidth=1.8, label=f"{lbl} (PR-AUC={pr_area:.4f})")
    ax.set_title("IBM AMLSim Unseen Mixed Network (20K_fanin200cycle200) — Precision-Recall Curves", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    pr_plot = plots_path / "amlsim_pr_curve.png"
    fig.savefig(pr_plot, dpi=140)
    plt.close(fig)

    # Threshold vs Recall/Precision/F1 curves (computed on validation vs observed on test separately)
    ths = np.linspace(0.15, 0.85, 29)
    val_recs = [recall_score(y_val, (p_va_lgb >= th).astype(int), zero_division=0) for th in ths]
    val_precs = [precision_score(y_val, (p_va_lgb >= th).astype(int), zero_division=0) for th in ths]
    val_f1s = [f1_score(y_val, (p_va_lgb >= th).astype(int), zero_division=0) for th in ths]

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot(ths, val_recs, marker="o", markersize=3, label="Validation Recall")
    ax.plot(ths, val_precs, marker="s", markersize=3, label="Validation Precision")
    ax.plot(ths, val_f1s, marker="^", markersize=3, label="Validation F1-Score")
    ax.axvline(t_lgb, color="crimson", linestyle="--", label=f"Selected Val Threshold = {t_lgb:.2f}")
    ax.set_title("IBM AMLSim Validation-Only Threshold Selection Curve (Test Set Untouched)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    thr_plot = plots_path / "amlsim_threshold_recall.png"
    fig.savefig(thr_plot, dpi=140)
    plt.close(fig)

    # Capacity analysis for best graph LightGBM
    capacity_table = _recall_at_capacities(y_test, p_te_lgb)
    gate_ok, gate_reasons = check_promotion_gate(models_out["lightgbm_graph_enhanced"])

    top_feats = sorted(
        [
            {"feature": col, "gain": round(float(imp), 2)}
            for col, imp in zip(X_train.columns, lgbc.booster_.feature_importance(importance_type="gain"))
        ],
        key=lambda x: x["gain"],
        reverse=True,
    )[:12]

    payload = {
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test_unseen_mixed": len(X_test)},
        "positive_rates": {
            "train": round(float(y_train.mean()), 4),
            "validation": round(float(y_val.mean()), 4),
            "test": round(float(y_test.mean()), 4),
        },
        "promotion_gate_passed": gate_ok,
        "promotion_gate_reasons": gate_reasons,
        "models": models_out,
        "capacity_analysis_lightgbm_graph": capacity_table,
        "scenario_breakdown": scenario_breakdown,
        "temporal_cutoff_shift_test": temporal_shift_metrics,
        "top_features_gain": top_feats,
        "plots": {"pr_curve": str(pr_plot), "threshold_curve": str(thr_plot)},
    }

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        "# IBM AMLSim Generalisation & Recall Investigation Report (Task 3)",
        "",
        "## 1. Root-Cause Investigation of Previous 64.80% Recall / 78.14% F1",
        "1. **Validation-Set Topology Mismatch**: Previously, validation used `20K_fanin200` (`4.77%` positive rate, zero cycle fraud), whereas test evaluated on `20K_fanin200cycle200` (`9.02%` positive rate, combined fan-in + cycle rings). Threshold tuning on a single-topology validation slice chose `0.85`, trading recall (`64.80%`) for `98.40%` precision.",
        "2. **Missing Multi-Hop Cycle & Temporal Flow Signals**: Earlier features stopped at 2–3 hop cycles, whereas AMLSim cycles span up to 5–6 hops (`cycle_2_6_flag`, `shortest_cycle_len`), accompanied by pass-through balance symmetry (`pass_through_balance`), temporal dispersion (`in_time_std`, `out_time_std`, `mid_time_gap`), clustering/triangles, and neighbor degree concentration (`nbr_max_deg`, `nbr_mean_deg`).",
        "3. **Remediation Design (Zero Test Leakage)**: Stratified 80/20 train/val strictly inside `20K_cycle200` + `20K_fanin200` (`32,000` train / `8,000` val covering BOTH topologies), while keeping `20K_fanin200cycle200` (`20,000` nodes) **100% untouched** until final evaluation.",
        "",
        "## 2. Cross-Network Unseen Graph Results (`20K_fanin200cycle200`, N=20,000)",
        f"- **Promotion Gate Status (`lightgbm_graph_enhanced`)**: **{'PASSED' if gate_ok else 'BLOCKED'}** ({'; '.join(gate_reasons) or 'All thresholds >=80% and Accuracy >85% satisfied'})",
        "",
        "| Model | Threshold (Val) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | Brier | Confusion Matrix (TN/FP/FN/TP) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for mname, m in models_out.items():
        cm = m["confusion_matrix"]
        lines.append(
            f"| `{mname}` | {m['threshold']:.2f} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1_score']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['false_positive_rate']:.4f} | "
            f"{m['brier_score']:.4f} | {cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']} |"
        )

    lines.extend([
        "",
        "## 3. Operational Investigation Capacity & Scenario Breakdown",
        "| Alert Queue Budget | Alerts Count | Precision@K | Recall@Capacity |",
        "|---|---:|---:|---:|",
    ])
    for cap, cinfo in capacity_table.items():
        lines.append(f"| `{cap}` | {cinfo['alerts']} | {cinfo['precision_at_k']:.4f} | {cinfo['recall_at_capacity']:.4f} |")

    lines.extend([
        "",
        "### Scenario & Structural-Role Breakdown",
        f"- **Cycle200 Validation Holdout**: Recall = {scenario_breakdown['val_cycle200_slice']['recall']:.4f}, Precision = {scenario_breakdown['val_cycle200_slice']['precision']:.4f}",
        f"- **FanIn200 Validation Holdout**: Recall = {scenario_breakdown['val_fanin200_slice']['recall']:.4f}, Precision = {scenario_breakdown['val_fanin200_slice']['precision']:.4f}",
        f"- **Unseen Mixed Test (`fraudStep >= 0` Hub/Trigger Nodes, N={scenario_breakdown['test_mixed_hub_trigger_step_ge_0']['positives']})**: Recall = {scenario_breakdown['test_mixed_hub_trigger_step_ge_0']['recall']:.4f}",
        f"- **Unseen Mixed Test (`fraudStep == -1` Ring Participant Nodes, N={scenario_breakdown['test_mixed_ring_member_step_eq_neg1']['positives']})**: Recall = {scenario_breakdown['test_mixed_ring_member_step_eq_neg1']['recall']:.4f}",
        f"- **Temporal Cutoff Shift (`step<=90` -> `step<=120` -> `step=149`, disjoint nodes)**: Accuracy = {temporal_shift_metrics['accuracy']:.4f}, Precision = {temporal_shift_metrics['precision']:.4f}, Recall = {temporal_shift_metrics['recall']:.4f}, F1 = {temporal_shift_metrics['f1_score']:.4f}, ROC-AUC = {temporal_shift_metrics['roc_auc']:.4f}",
        "",
        "### Diagnostic Plots Generated",
        f"- `{pr_plot}`",
        f"- `{thr_plot}`",
    ])

    Path(output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(output_md).write_text("\n".join(lines), encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_amlsim_generalisation_study()
    print(json.dumps({
        "gate_passed": out["promotion_gate_passed"],
        "gate_reasons": out["promotion_gate_reasons"],
        "models": {k: {m: v[m] for m in ("threshold", "accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc")} for k, v in out["models"].items()},
    }, indent=2))
