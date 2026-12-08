"""Deterministic, realistic synthetic data generators for Banking, Insurance, and Lending.

All identifiers are synthetic tokenized references. No protected personal characteristics
are generated or used as fraud predictors.
"""

from datetime import datetime, timedelta, timezone
import hashlib
from typing import Any

import numpy as np
import pandas as pd


def _doc_hash(seed_text: str) -> str:
    return "sha256_" + hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:24]


def generate_banking_dataset(n_transactions: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate chronologically ordered synthetic banking & UPI transactions with realistic fraud patterns."""
    rng = np.random.default_rng(seed)
    start_dt = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)

    n_accounts = 550
    accounts = [f"acct_{i:04d}" for i in range(1, n_accounts + 1)]
    devices = [f"dev_{i:04d}" for i in range(1, 380)]
    ips = [f"ip_{i:04d}" for i in range(1, 240)]
    merchants = [f"merch_{i:04d}" for i in range(1, 120)]

    # Assign each normal account a home device, IP, and trusted beneficiary pool
    acct_device = {a: devices[i % 340] for i, a in enumerate(accounts)}
    acct_ip = {a: ips[i % 210] for i, a in enumerate(accounts)}
    acct_peers = {
        a: list(rng.choice(accounts[:480], size=5, replace=False))
        for a in accounts
    }

    # Designated mule & ring accounts (used across time windows, including test period)
    mule_accounts = accounts[480:515]  # 35 mule accounts
    ring_devices = devices[340:355]    # 15 shared suspicious devices
    ring_ips = ips[210:225]            # 15 shared suspicious IPs
    dormant_accounts = accounts[515:540]

    rows: list[dict[str, Any]] = []
    tx_counter = 1

    # Generate ~84% legitimate baseline transactions across 60 days
    n_legit = int(n_transactions * 0.84)
    legit_minutes = np.sort(rng.integers(0, 60 * 24 * 60, size=n_legit))

    tx_types = ["UPI_P2P", "UPI_P2M", "IMPS", "NEFT", "RTGS", "CARD_ECOM", "WALLET_TRANSFER"]
    tx_type_probs = [0.42, 0.25, 0.14, 0.08, 0.03, 0.05, 0.03]
    channels = ["MOBILE_APP", "WEB_PORTAL", "API_GATEWAY", "POS_TERMINAL", "UPI_HANDLE"]

    for idx, mins in enumerate(legit_minutes):
        ts = start_dt + timedelta(minutes=int(mins))
        sender = accounts[int(rng.integers(0, 480))]
        # 82% known peer, 18% new beneficiary (realistic noise!)
        if rng.random() < 0.82:
            receiver = rng.choice(acct_peers[sender])
            if receiver == sender:
                receiver = accounts[(accounts.index(sender) + 1) % 480]
            ben_age = int(rng.integers(15, 720))
        else:
            receiver = accounts[int(rng.integers(0, 480))]
            if receiver == sender:
                receiver = accounts[(accounts.index(sender) + 2) % 480]
            ben_age = int(rng.integers(0, 12))

        ttype = str(rng.choice(tx_types, p=tx_type_probs))
        if ttype in ("RTGS", "NEFT"):
            amount = float(np.round(np.exp(rng.normal(9.4, 0.9)), 2))
            channel = "WEB_PORTAL"
        elif ttype in ("UPI_P2P", "UPI_P2M"):
            amount = float(np.round(np.exp(rng.normal(7.2, 1.05)), 2))
            channel = "UPI_HANDLE" if ttype == "UPI_P2P" else "MOBILE_APP"
        else:
            amount = float(np.round(np.exp(rng.normal(8.1, 0.95)), 2))
            channel = str(rng.choice(channels[:4]))

        amount = float(np.clip(amount, 50.0, 450000.0))
        # Occasional travel/new device for legit users (6% noise)
        dev = acct_device[sender] if rng.random() < 0.94 else devices[int(rng.integers(0, 340))]
        ip = acct_ip[sender] if rng.random() < 0.92 else ips[int(rng.integers(0, 210))]
        merch = rng.choice(merchants) if ttype in ("UPI_P2M", "CARD_ECOM") else None

        rows.append(
            {
                "transaction_id": f"tx_{tx_counter:07d}",
                "timestamp": ts,
                "sender_account_token": sender,
                "receiver_account_token": str(receiver),
                "amount": amount,
                "currency": "INR",
                "transaction_type": ttype,
                "payment_channel": channel,
                "merchant_token": str(merch) if merch else None,
                "device_token": dev,
                "ip_token": ip,
                "beneficiary_age": ben_age,
                "transaction_status": "COMPLETED" if rng.random() < 0.97 else "FAILED",
                "is_fraud_label": 0,
                "fraud_pattern": "legitimate",
            }
        )
        tx_counter += 1

    # Generate ~16% fraudulent & money-mule patterns evenly across the 60 days (train, val, test)
    n_fraud_target = n_transactions - len(rows)
    while len(rows) < n_transactions:
        day_offset = int(rng.integers(0, 59))
        base_hour = int(rng.choice([0, 1, 2, 3, 4, 11, 14, 19, 22, 23]))
        base_ts = start_dt + timedelta(days=day_offset, hours=base_hour, minutes=int(rng.integers(0, 55)))
        pattern = str(
            rng.choice(
                [
                    "velocity_burst",
                    "money_mule_fan_in_out",
                    "circular_layering",
                    "dormant_reactivation",
                    "shared_device_ring",
                ],
                p=[0.26, 0.28, 0.16, 0.14, 0.16],
            )
        )

        if pattern == "velocity_burst" and len(rows) + 4 <= n_transactions:
            sender = accounts[int(rng.integers(0, 480))]
            dev = ring_devices[int(rng.integers(0, len(ring_devices)))] if rng.random() < 0.7 else acct_device[sender]
            ip = ring_ips[int(rng.integers(0, len(ring_ips)))] if rng.random() < 0.7 else acct_ip[sender]
            burst_len = int(rng.integers(3, 6))
            for step in range(burst_len):
                if len(rows) >= n_transactions:
                    break
                ts = base_ts + timedelta(minutes=step * int(rng.integers(2, 7)))
                receiver = mule_accounts[int(rng.integers(0, len(mule_accounts)))]
                amt = float(np.round(rng.uniform(18000, 98000), 2))
                rows.append(
                    {
                        "transaction_id": f"tx_{tx_counter:07d}",
                        "timestamp": ts,
                        "sender_account_token": sender,
                        "receiver_account_token": receiver,
                        "amount": amt,
                        "currency": "INR",
                        "transaction_type": str(rng.choice(["UPI_P2P", "IMPS"])),
                        "payment_channel": "MOBILE_APP",
                        "merchant_token": None,
                        "device_token": dev,
                        "ip_token": ip,
                        "beneficiary_age": int(rng.integers(0, 4)),
                        "transaction_status": "COMPLETED",
                        "is_fraud_label": 1,
                        "fraud_pattern": "velocity_burst",
                    }
                )
                tx_counter += 1

        elif pattern == "money_mule_fan_in_out" and len(rows) + 4 <= n_transactions:
            mule = mule_accounts[int(rng.integers(0, len(mule_accounts)))]
            aggregator = accounts[540 + int(rng.integers(0, 10))]
            dev = ring_devices[int(rng.integers(0, len(ring_devices)))]
            ip = ring_ips[int(rng.integers(0, len(ring_ips)))]
            total_in = 0.0
            for step in range(3):
                if len(rows) >= n_transactions - 1:
                    break
                victim = accounts[int(rng.integers(0, 480))]
                amt = float(np.round(rng.uniform(14000, 65000), 2))
                total_in += amt
                rows.append(
                    {
                        "transaction_id": f"tx_{tx_counter:07d}",
                        "timestamp": base_ts + timedelta(minutes=step * 4),
                        "sender_account_token": victim,
                        "receiver_account_token": mule,
                        "amount": amt,
                        "currency": "INR",
                        "transaction_type": "UPI_P2P",
                        "payment_channel": "UPI_HANDLE",
                        "merchant_token": None,
                        "device_token": dev if rng.random() < 0.65 else acct_device[victim],
                        "ip_token": ip,
                        "beneficiary_age": int(rng.integers(0, 3)),
                        "transaction_status": "COMPLETED",
                        "is_fraud_label": 1,
                        "fraud_pattern": "money_mule_fan_in_out",
                    }
                )
                tx_counter += 1
            # Rapid onward movement from mule -> aggregator
            if len(rows) < n_transactions:
                rows.append(
                    {
                        "transaction_id": f"tx_{tx_counter:07d}",
                        "timestamp": base_ts + timedelta(minutes=15),
                        "sender_account_token": mule,
                        "receiver_account_token": aggregator,
                        "amount": float(np.round(total_in * rng.uniform(0.82, 0.96), 2)),
                        "currency": "INR",
                        "transaction_type": "IMPS",
                        "payment_channel": "API_GATEWAY",
                        "merchant_token": None,
                        "device_token": dev,
                        "ip_token": ip,
                        "beneficiary_age": int(rng.integers(0, 5)),
                        "transaction_status": "COMPLETED",
                        "is_fraud_label": 1,
                        "fraud_pattern": "money_mule_fan_in_out",
                    }
                )
                tx_counter += 1

        elif pattern == "circular_layering" and len(rows) + 3 <= n_transactions:
            cycle_nodes = list(rng.choice(mule_accounts, size=3, replace=False))
            dev = ring_devices[int(rng.integers(0, len(ring_devices)))]
            ip = ring_ips[int(rng.integers(0, len(ring_ips)))]
            amt = float(np.round(rng.uniform(35000, 145000), 2))
            for i in range(3):
                if len(rows) >= n_transactions:
                    break
                s = cycle_nodes[i]
                r = cycle_nodes[(i + 1) % 3]
                rows.append(
                    {
                        "transaction_id": f"tx_{tx_counter:07d}",
                        "timestamp": base_ts + timedelta(minutes=i * 6),
                        "sender_account_token": str(s),
                        "receiver_account_token": str(r),
                        "amount": float(np.round(amt * (0.96 ** i), 2)),
                        "currency": "INR",
                        "transaction_type": "IMPS",
                        "payment_channel": "WEB_PORTAL",
                        "merchant_token": None,
                        "device_token": dev,
                        "ip_token": ip,
                        "beneficiary_age": int(rng.integers(0, 6)),
                        "transaction_status": "COMPLETED",
                        "is_fraud_label": 1,
                        "fraud_pattern": "circular_layering",
                    }
                )
                tx_counter += 1

        elif pattern == "dormant_reactivation":
            sender = dormant_accounts[int(rng.integers(0, len(dormant_accounts)))]
            receiver = mule_accounts[int(rng.integers(0, len(mule_accounts)))]
            rows.append(
                {
                    "transaction_id": f"tx_{tx_counter:07d}",
                    "timestamp": base_ts,
                    "sender_account_token": sender,
                    "receiver_account_token": receiver,
                    "amount": float(np.round(rng.uniform(45000, 195000), 2)),
                    "currency": "INR",
                    "transaction_type": "NEFT",
                    "payment_channel": "WEB_PORTAL",
                    "merchant_token": None,
                    "device_token": ring_devices[int(rng.integers(0, len(ring_devices)))],
                    "ip_token": ring_ips[int(rng.integers(0, len(ring_ips)))],
                    "beneficiary_age": int(rng.integers(0, 2)),
                    "transaction_status": "COMPLETED",
                    "is_fraud_label": 1,
                    "fraud_pattern": "dormant_reactivation",
                }
            )
            tx_counter += 1

        else:  # shared_device_ring
            dev = ring_devices[int(rng.integers(0, len(ring_devices)))]
            ip = ring_ips[int(rng.integers(0, len(ring_ips)))]
            sender = accounts[int(rng.integers(0, 480))]
            receiver = mule_accounts[int(rng.integers(0, len(mule_accounts)))]
            rows.append(
                {
                    "transaction_id": f"tx_{tx_counter:07d}",
                    "timestamp": base_ts,
                    "sender_account_token": sender,
                    "receiver_account_token": receiver,
                    "amount": float(np.round(rng.uniform(12000, 88000), 2)),
                    "currency": "INR",
                    "transaction_type": "UPI_P2P",
                    "payment_channel": "MOBILE_APP",
                    "merchant_token": None,
                    "device_token": dev,
                    "ip_token": ip,
                    "beneficiary_age": int(rng.integers(0, 5)),
                    "transaction_status": "COMPLETED",
                    "is_fraud_label": 1,
                    "fraud_pattern": "shared_device_ring",
                }
            )
            tx_counter += 1

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    # Reassign chronological transaction IDs after sort so IDs follow time order
    df["transaction_id"] = [f"tx_{i+1:07d}" for i in range(len(df))]
    return df


def generate_insurance_claims_dataset(n_claims: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Generate chronologically ordered synthetic insurance claims with duplicate and collusion patterns."""
    rng = np.random.default_rng(seed)
    base_dt = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)

    policies = [f"pol_{i:04d}" for i in range(1, 901)]
    claimants = [f"clm_cust_{i:04d}" for i in range(1, 860)]
    providers = [f"prov_{i:04d}" for i in range(1, 121)]
    agents = [f"agt_{i:04d}" for i in range(1, 91)]
    pay_accts = [f"pay_{i:04d}" for i in range(1, 860)]

    collusive_providers = providers[105:120]
    collusive_agents = agents[78:90]
    shared_pay_accts = [f"pay_ring_{i:02d}" for i in range(1, 9)]

    claim_types = [
        "HEALTH_HOSPITALIZATION",
        "MOTOR_ACCIDENT",
        "MOTOR_THEFT",
        "LIFE_TERM",
        "PROPERTY_FIRE",
    ]
    type_baselines = {
        "HEALTH_HOSPITALIZATION": 85000.0,
        "MOTOR_ACCIDENT": 42000.0,
        "MOTOR_THEFT": 195000.0,
        "LIFE_TERM": 450000.0,
        "PROPERTY_FIRE": 260000.0,
    }

    rows: list[dict[str, Any]] = []
    claim_counter = 1
    n_legit = int(n_claims * 0.82)

    sub_days = np.sort(rng.uniform(0, 60, size=n_legit))
    for d in sub_days:
        sub_dt = base_dt + timedelta(days=float(d))
        policy_age_days = int(rng.integers(10, 900)) if rng.random() < 0.08 else int(rng.integers(45, 900))
        pol_start = sub_dt - timedelta(days=policy_age_days)
        inc_delay = int(rng.integers(1, 14))
        inc_dt = max(pol_start + timedelta(days=2), sub_dt - timedelta(days=inc_delay))

        idx = int(rng.integers(0, len(claimants)))
        ctype = str(rng.choice(claim_types, p=[0.44, 0.32, 0.08, 0.08, 0.08]))
        # 7% of legitimate claims are genuinely expensive or share a family payment account
        mult = rng.uniform(1.8, 3.0) if rng.random() < 0.07 else rng.lognormal(0.0, 0.38)
        amt = float(np.round(type_baselines[ctype] * mult, 2))
        doc_h = [_doc_hash(f"legit_doc_{claim_counter}_{k}") for k in range(int(rng.integers(1, 3)))]
        prov_pick = providers[int(rng.integers(0, len(providers)))] if rng.random() < 0.08 else providers[int(rng.integers(0, 105))]
        pay_pick = pay_accts[idx % 420] if rng.random() < 0.05 else pay_accts[idx]

        rows.append(
            {
                "claim_id": f"clm_{claim_counter:07d}",
                "policy_token": policies[idx % len(policies)],
                "claimant_token": claimants[idx],
                "provider_token": prov_pick,
                "agent_token": agents[int(rng.integers(0, 78))],
                "claim_type": ctype,
                "claim_amount": amt,
                "policy_start_date": pol_start,
                "incident_date": inc_dt,
                "submission_date": sub_dt,
                "payment_account_token": pay_pick,
                "supporting_document_hashes": doc_h,
                "claim_status": "SUBMITTED",
                "is_fraud_label": 0,
                "is_duplicate_label": 0,
                "fraud_pattern": "legitimate",
            }
        )
        claim_counter += 1

    # Fraud & duplicate claims (~18%)
    duplicate_pool_hashes = [_doc_hash(f"reused_invoice_{i}") for i in range(1, 28)]
    while len(rows) < n_claims:
        sub_dt = base_dt + timedelta(days=float(rng.uniform(1.0, 59.5)))
        pattern = str(
            rng.choice(
                [
                    "duplicate_doc_hash",
                    "suspiciously_early_claim",
                    "shared_payment_cluster",
                    "provider_agent_collusion",
                ],
                p=[0.28, 0.24, 0.24, 0.24],
            )
        )
        ctype = str(rng.choice(claim_types[:3], p=[0.5, 0.35, 0.15]))
        base_amt = type_baselines[ctype]

        if pattern == "duplicate_doc_hash":
            idx = int(rng.integers(0, len(claimants)))
            pol_start = sub_dt - timedelta(days=int(rng.integers(40, 360)))
            inc_dt = sub_dt - timedelta(days=int(rng.integers(1, 8)))
            doc_h = [duplicate_pool_hashes[int(rng.integers(0, len(duplicate_pool_hashes)))]]
            amt = float(np.round(base_amt * rng.uniform(1.1, 2.2), 2))
            rows.append(
                {
                    "claim_id": f"clm_{claim_counter:07d}",
                    "policy_token": policies[idx % len(policies)],
                    "claimant_token": claimants[idx],
                    "provider_token": providers[int(rng.integers(0, 105))],
                    "agent_token": agents[int(rng.integers(0, 78))],
                    "claim_type": ctype,
                    "claim_amount": amt,
                    "policy_start_date": pol_start,
                    "incident_date": inc_dt,
                    "submission_date": sub_dt,
                    "payment_account_token": pay_accts[idx],
                    "supporting_document_hashes": doc_h,
                    "claim_status": "SUBMITTED",
                    "is_fraud_label": 1,
                    "is_duplicate_label": 1,
                    "fraud_pattern": "duplicate_doc_hash",
                }
            )
        elif pattern == "suspiciously_early_claim":
            idx = int(rng.integers(0, len(claimants)))
            days_since_start = int(rng.integers(1, 14))
            pol_start = sub_dt - timedelta(days=days_since_start + int(rng.integers(1, 4)))
            inc_dt = pol_start + timedelta(days=days_since_start)
            amt = float(np.round(base_amt * rng.uniform(2.1, 4.2), 2))
            rows.append(
                {
                    "claim_id": f"clm_{claim_counter:07d}",
                    "policy_token": policies[idx % len(policies)],
                    "claimant_token": claimants[idx],
                    "provider_token": providers[int(rng.integers(0, len(providers)))],
                    "agent_token": collusive_agents[int(rng.integers(0, len(collusive_agents)))],
                    "claim_type": ctype,
                    "claim_amount": amt,
                    "policy_start_date": pol_start,
                    "incident_date": inc_dt,
                    "submission_date": sub_dt,
                    "payment_account_token": pay_accts[idx],
                    "supporting_document_hashes": [_doc_hash(f"early_{claim_counter}")],
                    "claim_status": "SUBMITTED",
                    "is_fraud_label": 1,
                    "is_duplicate_label": 0,
                    "fraud_pattern": "suspiciously_early_claim",
                }
            )
        elif pattern == "shared_payment_cluster":
            idx = int(rng.integers(0, len(claimants)))
            pol_start = sub_dt - timedelta(days=int(rng.integers(25, 200)))
            inc_dt = sub_dt - timedelta(days=int(rng.integers(1, 7)))
            amt = float(np.round(base_amt * rng.uniform(1.5, 3.0), 2))
            rows.append(
                {
                    "claim_id": f"clm_{claim_counter:07d}",
                    "policy_token": policies[idx % len(policies)],
                    "claimant_token": claimants[idx],
                    "provider_token": collusive_providers[int(rng.integers(0, len(collusive_providers)))],
                    "agent_token": agents[int(rng.integers(0, len(agents)))],
                    "claim_type": ctype,
                    "claim_amount": amt,
                    "policy_start_date": pol_start,
                    "incident_date": inc_dt,
                    "submission_date": sub_dt,
                    "payment_account_token": shared_pay_accts[int(rng.integers(0, len(shared_pay_accts)))],
                    "supporting_document_hashes": [_doc_hash(f"paycluster_{claim_counter}")],
                    "claim_status": "SUBMITTED",
                    "is_fraud_label": 1,
                    "is_duplicate_label": 0,
                    "fraud_pattern": "shared_payment_cluster",
                }
            )
        elif pattern == "provider_agent_collusion":
            idx = int(rng.integers(0, len(claimants)))
            pol_start = sub_dt - timedelta(days=int(rng.integers(15, 220)))
            inc_dt = sub_dt - timedelta(days=int(rng.integers(1, 10)))
            # Subtle collusion: some claims stay under 2x baseline so simple rules miss them
            mult = rng.uniform(1.05, 1.95) if rng.random() < 0.40 else rng.uniform(2.1, 4.4)
            amt = float(np.round(base_amt * mult, 2))
            rows.append(
                {
                    "claim_id": f"clm_{claim_counter:07d}",
                    "policy_token": policies[idx % len(policies)],
                    "claimant_token": claimants[idx],
                    "provider_token": collusive_providers[int(rng.integers(0, len(collusive_providers)))],
                    "agent_token": collusive_agents[int(rng.integers(0, len(collusive_agents)))],
                    "claim_type": ctype,
                    "claim_amount": amt,
                    "policy_start_date": pol_start,
                    "incident_date": inc_dt,
                    "submission_date": sub_dt,
                    "payment_account_token": shared_pay_accts[int(rng.integers(0, len(shared_pay_accts)))],
                    "supporting_document_hashes": [_doc_hash(f"collusion_{claim_counter}")],
                    "claim_status": "SUBMITTED",
                    "is_fraud_label": 1,
                    "is_duplicate_label": 0,
                    "fraud_pattern": "provider_agent_collusion",
                }
            )
        claim_counter += 1

    df = pd.DataFrame(rows).sort_values("submission_date").reset_index(drop=True)
    df["claim_id"] = [f"clm_{i+1:07d}" for i in range(len(df))]
    return df


def generate_lending_dataset(n_apps: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Generate chronologically ordered synthetic NBFC/Lending applications (no protected attributes)."""
    rng = np.random.default_rng(seed)
    base_dt = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)

    applicants = [f"app_cust_{i:04d}" for i in range(1, 1801)]
    devices = [f"ldev_{i:04d}" for i in range(1, 1301)]
    bank_accts = [f"lbank_{i:04d}" for i in range(1, 1601)]
    introducers = [f"intro_{i:04d}" for i in range(1, 81)]
    risky_introducers = introducers[68:80]
    shared_devices = [f"ldev_ring_{i:02d}" for i in range(1, 16)]
    shared_banks = [f"lbank_ring_{i:02d}" for i in range(1, 16)]
    reused_docs = [_doc_hash(f"reused_kyc_doc_{i}") for i in range(1, 35)]

    loan_types = ["PERSONAL_LOAN", "MSME_WORKING_CAPITAL", "TWO_WHEELER", "CONSUMER_DURABLE", "GOLD_LOAN"]
    income_bands = ["BAND_LOW", "BAND_LOWER_MID", "BAND_MID", "BAND_UPPER_MID", "BAND_HIGH"]
    band_limit = {
        "BAND_LOW": 80000.0,
        "BAND_LOWER_MID": 180000.0,
        "BAND_MID": 350000.0,
        "BAND_UPPER_MID": 750000.0,
        "BAND_HIGH": 1500000.0,
    }

    rows: list[dict[str, Any]] = []
    n_legit = int(n_apps * 0.84)
    ts_days = np.sort(rng.uniform(0, 60, size=n_legit))

    for i, d in enumerate(ts_days, start=1):
        ts = base_dt + timedelta(days=float(d))
        idx = int(rng.integers(0, len(applicants)))
        band = str(rng.choice(income_bands, p=[0.18, 0.26, 0.30, 0.18, 0.08]))
        # Realistic overlap: 8% of legitimate applicants apply for higher amounts or share household device
        req_mult = rng.uniform(1.05, 1.85) if rng.random() < 0.08 else rng.uniform(0.25, 1.05)
        req_amt = float(np.round(band_limit[band] * req_mult, 2))
        dev_pick = shared_devices[idx % len(shared_devices)] if rng.random() < 0.04 else devices[idx % len(devices)]
        intro_pick = (
            risky_introducers[idx % len(risky_introducers)]
            if rng.random() < 0.06
            else (introducers[int(rng.integers(0, 68))] if rng.random() < 0.65 else None)
        )
        rows.append(
            {
                "application_id": f"loan_{i:07d}",
                "applicant_token": applicants[idx],
                "loan_type": str(rng.choice(loan_types)),
                "requested_amount": req_amt,
                "income_band": band,
                "application_timestamp": ts,
                "device_token": dev_pick,
                "bank_account_token": bank_accts[idx % len(bank_accts)],
                "introducer_token": intro_pick,
                "document_hashes": [_doc_hash(f"kyc_{i}_{k}") for k in range(int(rng.integers(1, 3)))],
                "is_anomaly_label": 0,
                "anomaly_pattern": "normal",
            }
        )

    counter = len(rows) + 1
    while len(rows) < n_apps:
        ts = base_dt + timedelta(days=float(rng.uniform(0.5, 59.5)))
        pattern = str(
            rng.choice(
                ["repeated_application", "identity_account_mismatch", "doc_reuse", "introducer_ring"],
                p=[0.26, 0.26, 0.24, 0.24],
            )
        )
        band = str(rng.choice(income_bands[:4]))
        n_docs = int(rng.integers(1, 3))
        if pattern == "repeated_application":
            idx = int(rng.integers(0, 400))
            dev = shared_devices[idx % len(shared_devices)]
            bank = shared_banks[idx % len(shared_banks)]
            for step in range(2):
                if len(rows) >= n_apps:
                    break
                rows.append(
                    {
                        "application_id": f"loan_{counter:07d}",
                        "applicant_token": applicants[idx],
                        "loan_type": "PERSONAL_LOAN",
                        "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.85, 2.3), 2)),
                        "income_band": band,
                        "application_timestamp": ts + timedelta(hours=step * 3),
                        "device_token": dev,
                        "bank_account_token": bank,
                        "introducer_token": risky_introducers[idx % len(risky_introducers)],
                        "document_hashes": [_doc_hash(f"rep_{counter}_{k}") for k in range(n_docs)],
                        "is_anomaly_label": 1,
                        "anomaly_pattern": "repeated_application",
                    }
                )
                counter += 1
        elif pattern == "identity_account_mismatch":
            idx = int(rng.integers(400, len(applicants)))
            rows.append(
                {
                    "application_id": f"loan_{counter:07d}",
                    "applicant_token": applicants[idx],
                    "loan_type": "MSME_WORKING_CAPITAL",
                    "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.9, 2.5), 2)),
                    "income_band": band,
                    "application_timestamp": ts,
                    "device_token": shared_devices[int(rng.integers(0, len(shared_devices)))],
                    "bank_account_token": shared_banks[int(rng.integers(0, len(shared_banks)))],
                    "introducer_token": risky_introducers[int(rng.integers(0, len(risky_introducers)))],
                    "document_hashes": [_doc_hash(f"mismatch_{counter}_{k}") for k in range(n_docs)],
                    "is_anomaly_label": 1,
                    "anomaly_pattern": "identity_account_mismatch",
                }
            )
            counter += 1
        elif pattern == "doc_reuse":
            idx = int(rng.integers(0, len(applicants)))
            rows.append(
                {
                    "application_id": f"loan_{counter:07d}",
                    "applicant_token": applicants[idx],
                    "loan_type": "PERSONAL_LOAN",
                    "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.75, 2.0), 2)),
                    "income_band": band,
                    "application_timestamp": ts,
                    "device_token": shared_devices[int(rng.integers(0, len(shared_devices)))],
                    "bank_account_token": bank_accts[idx % len(bank_accts)],
                    "introducer_token": introducers[int(rng.integers(0, len(introducers)))],
                    "document_hashes": [reused_docs[int(rng.integers(0, len(reused_docs)))]]
                    + ([_doc_hash(f"extra_{counter}")] if n_docs > 1 else []),
                    "is_anomaly_label": 1,
                    "anomaly_pattern": "doc_reuse",
                }
            )
            counter += 1
        else:  # introducer_ring
            idx = int(rng.integers(0, len(applicants)))
            rows.append(
                {
                    "application_id": f"loan_{counter:07d}",
                    "applicant_token": applicants[idx],
                    "loan_type": "CONSUMER_DURABLE",
                    "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.95, 2.8), 2)),
                    "income_band": band,
                    "application_timestamp": ts,
                    "device_token": shared_devices[int(rng.integers(0, len(shared_devices)))],
                    "bank_account_token": shared_banks[int(rng.integers(0, len(shared_banks)))],
                    "introducer_token": risky_introducers[int(rng.integers(0, len(risky_introducers)))],
                    "document_hashes": [reused_docs[int(rng.integers(0, len(reused_docs)))]]
                    + ([_doc_hash(f"extra_in_{counter}")] if n_docs > 1 else []),
                    "is_anomaly_label": 1,
                    "anomaly_pattern": "introducer_ring",
                }
            )
            counter += 1

    df = pd.DataFrame(rows).sort_values("application_timestamp").reset_index(drop=True)
    df["application_id"] = [f"loan_{i+1:07d}" for i in range(len(df))]
    return df
