"""Causal, zero-leakage feature engineering for Banking & Financial Crime Intelligence."""

from collections import defaultdict, deque
from datetime import datetime
import math
from typing import Any

import numpy as np
import pandas as pd

BANKING_FEATURE_COLUMNS = [
    "log_amount",
    "amount_vs_sender_avg",
    "tx_count_1h",
    "tx_count_24h",
    "amount_sum_1h",
    "amount_sum_24h",
    "time_since_last_tx_hours",
    "is_dormant_reactivation",
    "is_night_hour",
    "beneficiary_age",
    "is_new_beneficiary",
    "is_first_time_pair",
    "sender_unique_receivers",
    "receiver_unique_senders",
    "receiver_in_count_24h",
    "rapid_onward_ratio",
    "shared_device_accounts",
    "shared_ip_accounts",
    "cycle_detected",
    "is_upi_or_imps",
]

TX_TYPE_RISK_SET = {"UPI_P2P", "IMPS", "WALLET_TRANSFER"}


def compute_banking_features_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal features over chronologically ordered banking transactions.

    Each transaction at row i uses only observations from rows < i to guarantee zero leakage.
    """
    ordered = df.sort_values("timestamp").reset_index(drop=True)

    sender_tx_times: dict[str, deque[tuple[float, float]]] = defaultdict(deque)  # (ts_sec, amount)
    sender_amt_sum: dict[str, float] = defaultdict(float)
    sender_amt_cnt: dict[str, int] = defaultdict(int)
    sender_last_ts: dict[str, float] = {}
    sender_receivers: dict[str, set[str]] = defaultdict(set)
    pair_seen: set[tuple[str, str]] = set()

    receiver_senders: dict[str, set[str]] = defaultdict(set)
    receiver_in_times: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
    # Track recent inbound to any account for rapid onward fund movement (mule pass-through)
    account_recent_inbound: dict[str, deque[tuple[float, float]]] = defaultdict(deque)

    device_accts: dict[str, set[str]] = defaultdict(set)
    ip_accts: dict[str, set[str]] = defaultdict(set)
    directed_edges: dict[str, set[str]] = defaultdict(set)

    features: list[dict[str, float]] = []

    for row in ordered.itertuples(index=False):
        ts_val = row.timestamp
        if isinstance(ts_val, str):
            ts_val = datetime.fromisoformat(ts_val)
        ts_sec = ts_val.timestamp()
        hour = ts_val.hour

        sender = row.sender_account_token
        receiver = row.receiver_account_token
        amount = float(row.amount)
        dev = getattr(row, "device_token", None)
        ip = getattr(row, "ip_token", None)
        ben_age = int(getattr(row, "beneficiary_age", 0))
        ttype = str(getattr(row, "transaction_type", "UPI_P2P"))

        # Prune 24h windows
        s_q = sender_tx_times[sender]
        while s_q and (ts_sec - s_q[0][0]) > 86400.0:
            s_q.popleft()
        r_q = receiver_in_times[receiver]
        while r_q and (ts_sec - r_q[0][0]) > 86400.0:
            r_q.popleft()
        inb_q = account_recent_inbound[sender]
        while inb_q and (ts_sec - inb_q[0][0]) > 3600.0:
            inb_q.popleft()

        tx_1h = sum(1 for t, _ in s_q if (ts_sec - t) <= 3600.0)
        tx_24h = len(s_q)
        amt_1h = sum(a for t, a in s_q if (ts_sec - t) <= 3600.0)
        amt_24h = sum(a for _, a in s_q)

        prev_cnt = sender_amt_cnt[sender]
        prev_avg = (sender_amt_sum[sender] / prev_cnt) if prev_cnt > 0 else amount
        amt_ratio = amount / max(prev_avg, 100.0)

        last_ts = sender_last_ts.get(sender)
        hours_since_last = ((ts_sec - last_ts) / 3600.0) if last_ts is not None else 720.0
        dormant_react = 1.0 if (hours_since_last >= 360.0 and amount >= 25000.0) else 0.0

        is_night = 1.0 if (hour <= 4 or hour >= 22) else 0.0
        is_first_pair = 0.0 if (sender, receiver) in pair_seen else 1.0

        recent_in_sum = sum(a for _, a in inb_q)
        rapid_onward = min(amount / recent_in_sum, 2.0) if recent_in_sum > 1000.0 else 0.0

        dev_shared = len(device_accts[dev]) if dev else 1
        ip_shared = len(ip_accts[ip]) if ip else 1

        # Causal 2-3 hop cycle check prior to inserting current edge
        cycle = 0.0
        r_outs = directed_edges.get(receiver, set())
        if sender in r_outs:
            cycle = 1.0
        else:
            for mid in r_outs:
                if sender in directed_edges.get(mid, ()):
                    cycle = 1.0
                    break

        features.append(
            {
                "log_amount": math.log1p(amount),
                "amount_vs_sender_avg": min(amt_ratio, 50.0),
                "tx_count_1h": float(tx_1h),
                "tx_count_24h": float(tx_24h),
                "amount_sum_1h": math.log1p(amt_1h),
                "amount_sum_24h": math.log1p(amt_24h),
                "time_since_last_tx_hours": min(hours_since_last, 1000.0),
                "is_dormant_reactivation": dormant_react,
                "is_night_hour": is_night,
                "beneficiary_age": float(ben_age),
                "is_new_beneficiary": 1.0 if ben_age <= 5 else 0.0,
                "is_first_time_pair": is_first_pair,
                "sender_unique_receivers": float(len(sender_receivers[sender])),
                "receiver_unique_senders": float(len(receiver_senders[receiver])),
                "receiver_in_count_24h": float(len(r_q)),
                "rapid_onward_ratio": float(rapid_onward),
                "shared_device_accounts": float(dev_shared),
                "shared_ip_accounts": float(ip_shared),
                "cycle_detected": cycle,
                "is_upi_or_imps": 1.0 if ttype in TX_TYPE_RISK_SET else 0.0,
            }
        )

        # Update causal historical state AFTER extracting features for row i
        s_q.append((ts_sec, amount))
        r_q.append((ts_sec, amount))
        account_recent_inbound[receiver].append((ts_sec, amount))
        sender_amt_sum[sender] += amount
        sender_amt_cnt[sender] += 1
        sender_last_ts[sender] = ts_sec
        sender_receivers[sender].add(receiver)
        receiver_senders[receiver].add(sender)
        pair_seen.add((sender, receiver))
        directed_edges[sender].add(receiver)
        if dev:
            device_accts[dev].add(sender)
        if ip:
            ip_accts[ip].add(sender)

    return pd.DataFrame(features, columns=BANKING_FEATURE_COLUMNS)


def compute_single_banking_features(
    *,
    amount: float,
    timestamp: datetime,
    beneficiary_age: int,
    transaction_type: str,
    sender_history: list[dict[str, Any]],
    receiver_recent_in_24h: int,
    recent_inbound_sum_1h: float,
    is_first_time_pair: bool,
    graph_signals: dict[str, Any],
) -> dict[str, float]:
    """Build single-event feature vector aligned exactly with BANKING_FEATURE_COLUMNS."""
    ts_sec = timestamp.timestamp()
    tx_1h = 0
    tx_24h = 0
    amt_1h = 0.0
    amt_24h = 0.0
    hist_amts: list[float] = []
    last_ts: float | None = None

    for item in sender_history:
        hts = item["timestamp"]
        if isinstance(hts, str):
            hts = datetime.fromisoformat(hts)
        h_sec = hts.timestamp()
        diff = ts_sec - h_sec
        if diff < 0:
            continue
        hamt = float(item["amount"])
        hist_amts.append(hamt)
        if last_ts is None or h_sec > last_ts:
            last_ts = h_sec
        if diff <= 86400.0:
            tx_24h += 1
            amt_24h += hamt
        if diff <= 3600.0:
            tx_1h += 1
            amt_1h += hamt

    prev_avg = float(np.mean(hist_amts)) if hist_amts else amount
    amt_ratio = min(amount / max(prev_avg, 100.0), 50.0)
    hours_since_last = ((ts_sec - last_ts) / 3600.0) if last_ts is not None else 720.0
    dormant_react = 1.0 if (hours_since_last >= 360.0 and amount >= 25000.0) else 0.0
    hour = timestamp.hour
    is_night = 1.0 if (hour <= 4 or hour >= 22) else 0.0
    rapid_onward = min(amount / recent_inbound_sum_1h, 2.0) if recent_inbound_sum_1h > 1000.0 else 0.0

    return {
        "log_amount": math.log1p(amount),
        "amount_vs_sender_avg": float(amt_ratio),
        "tx_count_1h": float(tx_1h),
        "tx_count_24h": float(tx_24h),
        "amount_sum_1h": math.log1p(amt_1h),
        "amount_sum_24h": math.log1p(amt_24h),
        "time_since_last_tx_hours": min(hours_since_last, 1000.0),
        "is_dormant_reactivation": dormant_react,
        "is_night_hour": is_night,
        "beneficiary_age": float(beneficiary_age),
        "is_new_beneficiary": 1.0 if beneficiary_age <= 5 else 0.0,
        "is_first_time_pair": 1.0 if is_first_time_pair else 0.0,
        "sender_unique_receivers": float(graph_signals.get("sender_unique_receivers", 0)),
        "receiver_unique_senders": float(graph_signals.get("receiver_unique_senders", 0)),
        "receiver_in_count_24h": float(receiver_recent_in_24h),
        "rapid_onward_ratio": float(rapid_onward),
        "shared_device_accounts": float(max(1, graph_signals.get("shared_device_accounts", 1))),
        "shared_ip_accounts": float(max(1, graph_signals.get("shared_ip_accounts", 1))),
        "cycle_detected": float(graph_signals.get("cycle_detected", 0)),
        "is_upi_or_imps": 1.0 if transaction_type in TX_TYPE_RISK_SET else 0.0,
    }
