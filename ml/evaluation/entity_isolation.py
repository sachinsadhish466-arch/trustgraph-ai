"""Phase 1: Joint Multi-Entity Connected-Component Isolation & Validation Splitter.

Enforces zero cross-partition token overlap across multiple entity dimensions jointly
using deterministic Disjoint-Set (Union-Find) connected components without touching
fraud labels or model predictions during group construction.
"""

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd


def _is_missing_token(val: Any) -> bool:
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except Exception:
        pass
    return str(val).strip() == ""


def compute_joint_connected_components(
    df: pd.DataFrame,
    entity_namespaces: list[tuple[str, str]],
) -> tuple[np.ndarray, dict[int, list[int]], dict[str, int]]:
    """Group record indices into connected components sharing any non-null entity token.

    Args:
        df: Input DataFrame (reset integer index 0..n-1 semantics used internally).
        entity_namespaces: List of (namespace, column_name). Columns sharing a
            namespace (e.g., ('account', 'sender_account_token') and
            ('account', 'receiver_account_token')) are unified across roles.

    Returns:
        (row_component_ids, components_dict, distinct_entity_counts)
    """
    n = len(df)
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1

    first_seen: dict[tuple[str, str], int] = {}
    unique_tokens: dict[str, set[str]] = defaultdict(set)

    for ns, col in entity_namespaces:
        if col not in df.columns:
            continue
        vals = df[col].tolist()
        for idx, raw_val in enumerate(vals):
            if _is_missing_token(raw_val):
                continue
            tok = str(raw_val).strip()
            key = (ns, tok)
            unique_tokens[ns].add(tok)
            prev_idx = first_seen.get(key)
            if prev_idx is None:
                first_seen[key] = idx
            else:
                union(prev_idx, idx)

    # Canonicalize component IDs cleanly in order of first appearance
    root_to_cid: dict[int, int] = {}
    row_cids = np.empty(n, dtype=int)
    comps: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        r = find(idx)
        cid = root_to_cid.get(r)
        if cid is None:
            cid = len(root_to_cid)
            root_to_cid[r] = cid
        row_cids[idx] = cid
        comps[cid].append(idx)

    entity_counts = {ns: len(toks) for ns, toks in unique_tokens.items()}
    return row_cids, dict(comps), entity_counts


def compute_overlap_matrix(
    partitions: dict[str, pd.DataFrame],
    entity_cols: list[str],
    label_col: str,
    cross_role_namespaces: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Independently compute pairwise & train+val-vs-test non-null entity overlaps."""
    overlaps: dict[str, Any] = {}
    tr_df = partitions.get("train", pd.DataFrame())
    va_df = partitions.get("val", pd.DataFrame())
    te_df = partitions.get("test", pd.DataFrame())

    def _tok_set(frame: pd.DataFrame, col: str, fraud_only: bool = False) -> set[str]:
        if frame.empty or col not in frame.columns:
            return set()
        sub = frame[frame[label_col] == 1] if (fraud_only and label_col in frame.columns) else frame
        return {str(v).strip() for v in sub[col].tolist() if not _is_missing_token(v)}

    max_any_overlap = 0
    for col in entity_cols:
        tr_all, va_all, te_all = _tok_set(tr_df, col), _tok_set(va_df, col), _tok_set(te_df, col)
        tr_fr, va_fr, te_fr = _tok_set(tr_df, col, True), _tok_set(va_df, col, True), _tok_set(te_df, col, True)

        tr_va = len(tr_all & va_all)
        tr_te = len(tr_all & te_all)
        va_te = len(va_all & te_all)
        trva_te = len((tr_all | va_all) & te_all)
        max_any_overlap = max(max_any_overlap, tr_va, tr_te, va_te, trva_te)

        overlaps[col] = {
            "train_val_all": tr_va,
            "train_test_all": tr_te,
            "val_test_all": va_te,
            "train_or_val_vs_test_all": trva_te,
            "train_or_val_vs_test_fraud": len((tr_fr | va_fr) & te_fr),
        }

    # Verify cross-role namespace isolation (e.g. sender in train vs receiver in test)
    if cross_role_namespaces:
        ns_cols: dict[str, list[str]] = defaultdict(list)
        for ns, col in cross_role_namespaces:
            ns_cols[ns].append(col)
        for ns, cols in ns_cols.items():
            if len(cols) > 1:
                def _ns_set(frame: pd.DataFrame) -> set[str]:
                    s: set[str] = set()
                    for c in cols:
                        s |= _tok_set(frame, c)
                    return s

                s_tr, s_va, s_te = _ns_set(tr_df), _ns_set(va_df), _ns_set(te_df)
                cross_ov = max(len(s_tr & s_va), len(s_tr & s_te), len(s_va & s_te))
                max_any_overlap = max(max_any_overlap, cross_ov)
                overlaps[f"_namespace_{ns}_cross_role"] = {
                    "train_val_all": len(s_tr & s_va),
                    "train_test_all": len(s_tr & s_te),
                    "val_test_all": len(s_va & s_te),
                    "train_or_val_vs_test_all": len((s_tr | s_va) & s_te),
                }

    return {"columns": overlaps, "max_cross_partition_overlap": max_any_overlap}


def split_by_joint_entity_components(
    df: pd.DataFrame,
    *,
    entity_namespaces: list[tuple[str, str]],
    label_col: str,
    ts_col: str | None = None,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """Partition records strictly along connected entity components without label leakage.

    If a giant connected component forces any partition to lose a class (0 positives
    or 0 negatives), marks viable=False / status='BLOCKED' rather than silently
    relaxing entity isolation.
    """
    if len(df) == 0:
        raise ValueError("Cannot split empty DataFrame")

    row_cids, comps, entity_counts = compute_joint_connected_components(df, entity_namespaces)
    n_total = len(df)
    n_comps = len(comps)
    comp_ids = list(comps.keys())

    # Deterministic permutation of component IDs WITHOUT looking at fraud labels
    rng = np.random.default_rng(seed)
    rng.shuffle(comp_ids)
    # Place largest components first inside shuffled buckets so partition targets stay balanced
    comp_ids.sort(key=lambda cid: len(comps[cid]), reverse=True)

    targets = {
        "train": train_frac * n_total,
        "val": val_frac * n_total,
        "test": test_frac * n_total,
    }
    assigned_rows: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    comp_partition: dict[int, str] = {}

    for cid in comp_ids:
        # Pick partition with largest remaining proportional capacity deficit (purely structural, zero label access)
        best_part = max(
            ("train", "val", "test"),
            key=lambda p: (targets[p] - len(assigned_rows[p])) / max(targets[p], 1.0),
        )
        comp_partition[cid] = best_part
        assigned_rows[best_part].extend(comps[cid])

    partitions: dict[str, pd.DataFrame] = {}
    class_distribution: dict[str, dict[str, Any]] = {}
    for pname in ("train", "val", "test"):
        idxs = assigned_rows[pname]
        sub = df.iloc[idxs].copy()
        if ts_col and ts_col in sub.columns and not sub.empty:
            sub = sub.sort_values(ts_col)
        sub = sub.reset_index(drop=True)
        partitions[pname] = sub
        pos_cnt = int(sub[label_col].sum()) if (not sub.empty and label_col in sub.columns) else 0
        tot_cnt = len(sub)
        neg_cnt = tot_cnt - pos_cnt
        class_distribution[pname] = {
            "total": tot_cnt,
            "pos": pos_cnt,
            "neg": neg_cnt,
            "pos_pct": round((pos_cnt / tot_cnt) * 100.0, 2) if tot_cnt > 0 else 0.0,
        }

    # Check component integrity: every component mapped to exactly one partition
    split_violations = 0
    for cid, idxs in comps.items():
        if len({comp_partition[cid]}) != 1 or not idxs:
            split_violations += 1

    # Verify cross-partition token overlaps independently
    distinct_cols = list(dict.fromkeys(col for _, col in entity_namespaces if col in df.columns))
    overlap_report = compute_overlap_matrix(
        partitions,
        distinct_cols,
        label_col,
        cross_role_namespaces=entity_namespaces,
    )

    comp_sizes = sorted((len(v) for v in comps.values()), reverse=True)
    both_classes_present = all(
        d["total"] > 0 and d["pos"] > 0 and d["neg"] > 0 for d in class_distribution.values()
    )
    zero_overlap = overlap_report["max_cross_partition_overlap"] == 0

    block_reasons: list[str] = []
    if not zero_overlap:
        block_reasons.append(f"Non-zero entity overlap detected: {overlap_report['max_cross_partition_overlap']}")
    if split_violations > 0:
        block_reasons.append(f"Connected component integrity violations: {split_violations}")
    if not both_classes_present:
        bad_parts = [
            f"{p}(total={d['total']}, pos={d['pos']}, neg={d['neg']})"
            for p, d in class_distribution.items()
            if d["total"] == 0 or d["pos"] == 0 or d["neg"] == 0
        ]
        block_reasons.append(
            f"Giant connected component (largest={comp_sizes[0]}/{n_total}) left non-viable partition(s): {', '.join(bad_parts)}"
        )

    viable = zero_overlap and split_violations == 0 and both_classes_present
    return {
        "status": "PASS" if viable else "BLOCKED",
        "viable": viable,
        "block_reasons": block_reasons,
        "seed": seed,
        "total_records": n_total,
        "excluded_records": 0,
        "num_components": n_comps,
        "largest_component_size": comp_sizes[0] if comp_sizes else 0,
        "top_10_component_sizes": comp_sizes[:10],
        "entity_counts": entity_counts,
        "class_distribution": class_distribution,
        "overlap_matrix": overlap_report,
        "component_split_violations": split_violations,
        "partitions": partitions,
        "row_component_ids": row_cids,
    }
