"""Hybrid Graph Intelligence Engine (NetworkX + optional Neo4j mirror)."""

from collections import defaultdict
from datetime import datetime
import threading
from typing import Any

import networkx as nx

from backend.core.config import get_settings
from backend.core.logging import get_logger
from graph.algorithms.analytics import (
    compute_centrality_and_communities,
    compute_node2vec_embedding_table,
    rank_similar_accounts_from_table,
)
from graph.entities.schema import EntityType, RelationType
from graph.queries.cypher import (
    CONSTRAINTS_CYPHER,
    UPSERT_BANK_TX_CYPHER,
    UPSERT_INSURANCE_CLAIM_CYPHER,
)

logger = get_logger(__name__)


def _node_key(tenant_id: str, entity_type: EntityType, entity_id: str) -> str:
    return f"{tenant_id}::{entity_type.value}::{entity_id}"


def _to_epoch_sec(ts: datetime | str | None) -> float:
    if ts is None:
        return 0.0
    if isinstance(ts, str):
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    else:
        dt = ts
    return dt.timestamp()


class GraphIntelligenceStore:
    """Thread-safe multi-tenant financial entity graph store with Neo4j dual-write support."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._graphs: dict[str, nx.MultiDiGraph] = defaultdict(nx.MultiDiGraph)
        # Fast lookup indices per tenant for O(1) feature extraction (with timestamps for temporal cutoff)
        self._device_accounts: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self._ip_accounts: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self._device_account_events: dict[str, dict[str, list[tuple[float, str]]]] = defaultdict(lambda: defaultdict(list))
        self._ip_account_events: dict[str, dict[str, list[tuple[float, str]]]] = defaultdict(lambda: defaultdict(list))
        self._payment_claimants: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self._provider_claims: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._agent_provider_pairs: dict[str, dict[tuple[str, str], int]] = defaultdict(lambda: defaultdict(int))
        self._payment_claim_events: dict[str, dict[str, list[tuple[float, str]]]] = defaultdict(lambda: defaultdict(list))
        self._provider_claim_events: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._agent_provider_events: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(lambda: defaultdict(list))
        self._device_applicants: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self._bank_applicants: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self._introducer_apps: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._device_loan_events: dict[str, dict[str, list[tuple[float, str]]]] = defaultdict(lambda: defaultdict(list))
        self._bank_loan_events: dict[str, dict[str, list[tuple[float, str]]]] = defaultdict(lambda: defaultdict(list))
        self._introducer_loan_events: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._community_cache: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {}
        self._node2vec_cache: dict[str, tuple[tuple[int, int], dict[str, Any] | None]] = {}
        self._neo4j_driver = None
        self._init_neo4j()

    def _init_neo4j(self) -> None:
        settings = get_settings()
        if not settings.neo4j_enabled:
            return
        try:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password),
            )
            driver.verify_connectivity()
            with driver.session() as session:
                for stmt in CONSTRAINTS_CYPHER:
                    session.run(stmt)
            self._neo4j_driver = driver
            logger.info("Connected to Neo4j graph store")
        except Exception as exc:
            logger.warning(f"Neo4j unavailable, using NetworkX graph engine: {exc}")
            self._neo4j_driver = None

    def clear_tenant(self, tenant_id: str) -> None:
        with self._lock:
            self._graphs.pop(tenant_id, None)
            self._device_accounts.pop(tenant_id, None)
            self._ip_accounts.pop(tenant_id, None)
            self._device_account_events.pop(tenant_id, None)
            self._ip_account_events.pop(tenant_id, None)
            self._payment_claimants.pop(tenant_id, None)
            self._provider_claims.pop(tenant_id, None)
            self._agent_provider_pairs.pop(tenant_id, None)
            self._payment_claim_events.pop(tenant_id, None)
            self._provider_claim_events.pop(tenant_id, None)
            self._agent_provider_events.pop(tenant_id, None)
            self._device_applicants.pop(tenant_id, None)
            self._bank_applicants.pop(tenant_id, None)
            self._introducer_apps.pop(tenant_id, None)
            self._device_loan_events.pop(tenant_id, None)
            self._bank_loan_events.pop(tenant_id, None)
            self._introducer_loan_events.pop(tenant_id, None)
            self._community_cache.pop(tenant_id, None)
            self._node2vec_cache.pop(tenant_id, None)

    def _upsert_node(self, g: nx.MultiDiGraph, key: str, entity_type: EntityType, entity_id: str, **attrs: Any) -> None:
        if key not in g:
            g.add_node(key, entity_type=entity_type.value, entity_id=entity_id, **attrs)
        elif attrs:
            g.nodes[key].update(attrs)

    def ingest_transaction(
        self,
        *,
        tenant_id: str,
        transaction_id: str,
        sender: str,
        receiver: str,
        amount: float,
        timestamp: datetime | str,
        transaction_type: str,
        payment_channel: str,
        device_token: str | None = None,
        ip_token: str | None = None,
        merchant_token: str | None = None,
        mirror_neo4j: bool = True,
    ) -> None:
        ts_str = timestamp.isoformat() if isinstance(timestamp, datetime) else str(timestamp)
        ts_epoch = _to_epoch_sec(timestamp)
        with self._lock:
            g = self._graphs[tenant_id]
            s_key = _node_key(tenant_id, EntityType.ACCOUNT, sender)
            r_key = _node_key(tenant_id, EntityType.ACCOUNT, receiver)
            self._upsert_node(g, s_key, EntityType.ACCOUNT, sender)
            self._upsert_node(g, r_key, EntityType.ACCOUNT, receiver)
            g.add_edge(
                s_key,
                r_key,
                key=transaction_id,
                relation=RelationType.TRANSFERS_TO.value,
                transaction_id=transaction_id,
                amount=float(amount),
                timestamp=ts_str,
                ts_epoch=ts_epoch,
                transaction_type=transaction_type,
                payment_channel=payment_channel,
            )
            if device_token:
                d_key = _node_key(tenant_id, EntityType.DEVICE, device_token)
                self._upsert_node(g, d_key, EntityType.DEVICE, device_token)
                if not g.has_edge(s_key, d_key):
                    g.add_edge(s_key, d_key, relation=RelationType.USES_DEVICE.value)
                self._device_accounts[tenant_id][device_token].add(sender)
                self._device_account_events[tenant_id][device_token].append((ts_epoch, sender))
            if ip_token:
                ip_key = _node_key(tenant_id, EntityType.IP_ADDRESS, ip_token)
                self._upsert_node(g, ip_key, EntityType.IP_ADDRESS, ip_token)
                if not g.has_edge(s_key, ip_key):
                    g.add_edge(s_key, ip_key, relation=RelationType.SHARES_IDENTIFIER.value)
                self._ip_accounts[tenant_id][ip_token].add(sender)
                self._ip_account_events[tenant_id][ip_token].append((ts_epoch, sender))
            if merchant_token:
                m_key = _node_key(tenant_id, EntityType.MERCHANT, merchant_token)
                self._upsert_node(g, m_key, EntityType.MERCHANT, merchant_token)
                g.add_edge(
                    s_key,
                    m_key,
                    key=f"{transaction_id}_m",
                    relation=RelationType.TRANSFERS_TO.value,
                    amount=float(amount),
                )

        if mirror_neo4j and self._neo4j_driver is not None:
            try:
                with self._neo4j_driver.session() as session:
                    session.run(
                        UPSERT_BANK_TX_CYPHER,
                        tenant_id=tenant_id,
                        sender=sender,
                        receiver=receiver,
                        transaction_id=transaction_id,
                        amount=float(amount),
                        timestamp=ts_str,
                        payment_channel=payment_channel,
                        transaction_type=transaction_type,
                        device_token=device_token,
                        ip_token=ip_token,
                        merchant_token=merchant_token,
                    )
            except Exception as exc:
                logger.warning(f"Neo4j transaction mirror failed: {exc}")

    def ingest_claim(
        self,
        *,
        tenant_id: str,
        claim_id: str,
        policy_token: str,
        claimant_token: str,
        provider_token: str,
        agent_token: str,
        payment_account_token: str,
        claim_amount: float,
        claim_type: str,
        timestamp: datetime | str | None = None,
        mirror_neo4j: bool = True,
    ) -> None:
        ts_epoch = _to_epoch_sec(timestamp)
        with self._lock:
            g = self._graphs[tenant_id]
            cust_k = _node_key(tenant_id, EntityType.CUSTOMER, claimant_token)
            pol_k = _node_key(tenant_id, EntityType.INSURANCE_POLICY, policy_token)
            clm_k = _node_key(tenant_id, EntityType.CLAIM, claim_id)
            agt_k = _node_key(tenant_id, EntityType.AGENT, agent_token)
            prov_k = _node_key(tenant_id, EntityType.PROVIDER, provider_token)
            pay_k = _node_key(tenant_id, EntityType.PAYMENT_ACCOUNT, payment_account_token)

            self._upsert_node(g, cust_k, EntityType.CUSTOMER, claimant_token)
            self._upsert_node(g, pol_k, EntityType.INSURANCE_POLICY, policy_token)
            self._upsert_node(g, clm_k, EntityType.CLAIM, claim_id, amount=float(claim_amount), claim_type=claim_type)
            self._upsert_node(g, agt_k, EntityType.AGENT, agent_token)
            self._upsert_node(g, prov_k, EntityType.PROVIDER, provider_token)
            self._upsert_node(g, pay_k, EntityType.PAYMENT_ACCOUNT, payment_account_token)

            if not g.has_edge(cust_k, pol_k):
                g.add_edge(cust_k, pol_k, relation=RelationType.OWNS.value)
            g.add_edge(pol_k, clm_k, relation=RelationType.SUBMITTED.value, ts_epoch=ts_epoch)
            g.add_edge(clm_k, agt_k, relation=RelationType.REFERRED_BY.value, ts_epoch=ts_epoch)
            g.add_edge(clm_k, prov_k, relation=RelationType.SERVICED_BY.value, ts_epoch=ts_epoch)
            g.add_edge(clm_k, pay_k, relation=RelationType.LINKED_TO.value, ts_epoch=ts_epoch)

            self._payment_claimants[tenant_id][payment_account_token].add(claimant_token)
            self._provider_claims[tenant_id][provider_token] += 1
            self._agent_provider_pairs[tenant_id][(agent_token, provider_token)] += 1
            self._payment_claim_events[tenant_id][payment_account_token].append((ts_epoch, claimant_token))
            self._provider_claim_events[tenant_id][provider_token].append(ts_epoch)
            self._agent_provider_events[tenant_id][(agent_token, provider_token)].append(ts_epoch)

        if mirror_neo4j and self._neo4j_driver is not None:
            try:
                with self._neo4j_driver.session() as session:
                    session.run(
                        UPSERT_INSURANCE_CLAIM_CYPHER,
                        tenant_id=tenant_id,
                        claimant=claimant_token,
                        policy=policy_token,
                        claim_id=claim_id,
                        claim_amount=float(claim_amount),
                        claim_type=claim_type,
                        agent=agent_token,
                        provider=provider_token,
                        payment_account=payment_account_token,
                    )
            except Exception as exc:
                logger.warning(f"Neo4j claim mirror failed: {exc}")

    def ingest_loan(
        self,
        *,
        tenant_id: str,
        application_id: str,
        applicant_token: str,
        device_token: str,
        bank_account_token: str,
        introducer_token: str | None,
        requested_amount: float,
        timestamp: datetime | str | None = None,
    ) -> None:
        ts_epoch = _to_epoch_sec(timestamp)
        with self._lock:
            g = self._graphs[tenant_id]
            app_cust_k = _node_key(tenant_id, EntityType.CUSTOMER, applicant_token)
            loan_k = _node_key(tenant_id, EntityType.LOAN_APPLICATION, application_id)
            dev_k = _node_key(tenant_id, EntityType.DEVICE, device_token)
            bank_k = _node_key(tenant_id, EntityType.ACCOUNT, bank_account_token)

            self._upsert_node(g, app_cust_k, EntityType.CUSTOMER, applicant_token)
            self._upsert_node(g, loan_k, EntityType.LOAN_APPLICATION, application_id, amount=float(requested_amount))
            self._upsert_node(g, dev_k, EntityType.DEVICE, device_token)
            self._upsert_node(g, bank_k, EntityType.ACCOUNT, bank_account_token)

            g.add_edge(app_cust_k, loan_k, relation=RelationType.SUBMITTED.value, ts_epoch=ts_epoch)
            g.add_edge(loan_k, dev_k, relation=RelationType.USES_DEVICE.value, ts_epoch=ts_epoch)
            g.add_edge(loan_k, bank_k, relation=RelationType.LINKED_TO.value, ts_epoch=ts_epoch)

            if introducer_token:
                intro_k = _node_key(tenant_id, EntityType.INTRODUCER, introducer_token)
                self._upsert_node(g, intro_k, EntityType.INTRODUCER, introducer_token)
                g.add_edge(loan_k, intro_k, relation=RelationType.REFERRED_BY.value, ts_epoch=ts_epoch)
                self._introducer_apps[tenant_id][introducer_token] += 1
                self._introducer_loan_events[tenant_id][introducer_token].append(ts_epoch)

            self._device_applicants[tenant_id][device_token].add(applicant_token)
            self._bank_applicants[tenant_id][bank_account_token].add(applicant_token)
            self._device_loan_events[tenant_id][device_token].append((ts_epoch, applicant_token))
            self._bank_loan_events[tenant_id][bank_account_token].append((ts_epoch, applicant_token))

    def get_banking_signals(
        self,
        *,
        tenant_id: str,
        sender: str,
        receiver: str,
        device_token: str | None,
        ip_token: str | None,
        cutoff_ts: datetime | str | None = None,
    ) -> dict[str, Any]:
        """Compute strictly causal graph risk signals for a banking transaction (< cutoff_ts when provided)."""
        cutoff_epoch = _to_epoch_sec(cutoff_ts) if cutoff_ts is not None else None
        with self._lock:
            g = self._graphs[tenant_id]
            s_key = _node_key(tenant_id, EntityType.ACCOUNT, sender)
            r_key = _node_key(tenant_id, EntityType.ACCOUNT, receiver)

            def _edge_allowed(d: dict[str, Any]) -> bool:
                if d.get("relation") != RelationType.TRANSFERS_TO.value:
                    return False
                if cutoff_epoch is None:
                    return True
                return float(d.get("ts_epoch", 0.0)) < cutoff_epoch

            s_out_edges = [(u, v) for u, v, d in g.out_edges(s_key, data=True) if _edge_allowed(d)] if s_key in g else []
            s_in_edges = [(u, v) for u, v, d in g.in_edges(s_key, data=True) if _edge_allowed(d)] if s_key in g else []
            r_in_edges = [(u, v) for u, v, d in g.in_edges(r_key, data=True) if _edge_allowed(d)] if r_key in g else []
            r_out_edges = [(u, v) for u, v, d in g.out_edges(r_key, data=True) if _edge_allowed(d)] if r_key in g else []

            sender_out_deg = len(s_out_edges)
            sender_in_deg = len(s_in_edges)
            receiver_in_deg = len(r_in_edges)
            receiver_out_deg = len(r_out_edges)

            receiver_unique_senders = len(
                {u for u, _ in r_in_edges if g.nodes[u].get("entity_type") == EntityType.ACCOUNT.value}
            )
            sender_unique_receivers = len(
                {v for _, v in s_out_edges if g.nodes[v].get("entity_type") == EntityType.ACCOUNT.value}
            )

            if cutoff_epoch is None:
                shared_dev_accts = len(self._device_accounts[tenant_id].get(device_token or "", set()))
                shared_ip_accts = len(self._ip_accounts[tenant_id].get(ip_token or "", set()))
            else:
                shared_dev_accts = len(
                    {acct for ts, acct in self._device_account_events[tenant_id].get(device_token or "", []) if ts < cutoff_epoch}
                )
                shared_ip_accts = len(
                    {acct for ts, acct in self._ip_account_events[tenant_id].get(ip_token or "", []) if ts < cutoff_epoch}
                )

            # Check short cycle existence (receiver -> ... -> sender within 2-3 hops prior to cutoff_epoch)
            cycle_detected = False
            if s_key in g and r_key in g:
                r_out = {v for _, v in r_out_edges}
                if s_key in r_out:
                    cycle_detected = True
                else:
                    for mid in list(r_out)[:25]:
                        mid_edges = g.get_edge_data(mid, s_key) or {}
                        if any(_edge_allowed(ed) for ed in mid_edges.values()):
                            cycle_detected = True
                            break

            indicators: list[dict[str, Any]] = []
            if receiver_unique_senders >= 5:
                indicators.append({
                    "indicator": "MULE_FAN_IN_HUB",
                    "severity": "HIGH" if receiver_unique_senders >= 10 else "MEDIUM",
                    "evidence": f"Receiver {receiver} received funds from {receiver_unique_senders} distinct accounts",
                })
            if shared_dev_accts >= 3:
                indicators.append({
                    "indicator": "SHARED_DEVICE_CLUSTER",
                    "severity": "HIGH" if shared_dev_accts >= 5 else "MEDIUM",
                    "evidence": f"Device {device_token} linked to {shared_dev_accts} distinct accounts",
                })
            if shared_ip_accts >= 4:
                indicators.append({
                    "indicator": "SHARED_IP_CLUSTER",
                    "severity": "MEDIUM",
                    "evidence": f"IP {ip_token} associated with {shared_ip_accts} distinct accounts",
                })
            if cycle_detected:
                indicators.append({
                    "indicator": "CIRCULAR_FUND_FLOW",
                    "severity": "HIGH",
                    "evidence": f"Return path detected between {receiver} and {sender} within 3 hops",
                })

            return {
                "sender_out_degree": sender_out_deg,
                "sender_in_degree": sender_in_deg,
                "receiver_in_degree": receiver_in_deg,
                "receiver_out_degree": receiver_out_deg,
                "receiver_unique_senders": receiver_unique_senders,
                "sender_unique_receivers": sender_unique_receivers,
                "shared_device_accounts": shared_dev_accts,
                "shared_ip_accounts": shared_ip_accts,
                "cycle_detected": 1 if cycle_detected else 0,
                "indicators": indicators,
            }

    def get_insurance_signals(
        self,
        *,
        tenant_id: str,
        provider_token: str,
        agent_token: str,
        payment_account_token: str,
        cutoff_ts: datetime | str | None = None,
    ) -> dict[str, Any]:
        cutoff_epoch = _to_epoch_sec(cutoff_ts) if cutoff_ts is not None else None
        with self._lock:
            if cutoff_epoch is None:
                shared_pay_claimants = len(self._payment_claimants[tenant_id].get(payment_account_token, set()))
                prov_claims = self._provider_claims[tenant_id].get(provider_token, 0)
                pair_claims = self._agent_provider_pairs[tenant_id].get((agent_token, provider_token), 0)
            else:
                shared_pay_claimants = len(
                    {c for ts, c in self._payment_claim_events[tenant_id].get(payment_account_token, []) if ts < cutoff_epoch}
                )
                prov_claims = sum(
                    1 for ts in self._provider_claim_events[tenant_id].get(provider_token, []) if ts < cutoff_epoch
                )
                pair_claims = sum(
                    1 for ts in self._agent_provider_events[tenant_id].get((agent_token, provider_token), []) if ts < cutoff_epoch
                )

            indicators: list[dict[str, Any]] = []
            if shared_pay_claimants >= 2:
                indicators.append({
                    "indicator": "SHARED_PAYMENT_ACCOUNT",
                    "severity": "HIGH" if shared_pay_claimants >= 4 else "MEDIUM",
                    "evidence": f"Payment account {payment_account_token} linked to {shared_pay_claimants} distinct claimants",
                })
            if pair_claims >= 3:
                indicators.append({
                    "indicator": "AGENT_PROVIDER_CLUSTER",
                    "severity": "HIGH" if pair_claims >= 6 else "MEDIUM",
                    "evidence": f"Agent {agent_token} and Provider {provider_token} co-occur in {pair_claims} claims",
                })
            return {
                "shared_payment_claimants": shared_pay_claimants,
                "provider_claim_volume": prov_claims,
                "agent_provider_pair_count": pair_claims,
                "indicators": indicators,
            }

    def get_lending_signals(
        self,
        *,
        tenant_id: str,
        device_token: str,
        bank_account_token: str,
        introducer_token: str | None,
        cutoff_ts: datetime | str | None = None,
    ) -> dict[str, Any]:
        cutoff_epoch = _to_epoch_sec(cutoff_ts) if cutoff_ts is not None else None
        with self._lock:
            if cutoff_epoch is None:
                dev_apps = len(self._device_applicants[tenant_id].get(device_token, set()))
                bank_apps = len(self._bank_applicants[tenant_id].get(bank_account_token, set()))
                intro_count = self._introducer_apps[tenant_id].get(introducer_token or "", 0)
            else:
                dev_apps = len(
                    {a for ts, a in self._device_loan_events[tenant_id].get(device_token, []) if ts < cutoff_epoch}
                )
                bank_apps = len(
                    {a for ts, a in self._bank_loan_events[tenant_id].get(bank_account_token, []) if ts < cutoff_epoch}
                )
                intro_count = sum(
                    1 for ts in self._introducer_loan_events[tenant_id].get(introducer_token or "", []) if ts < cutoff_epoch
                )

            indicators: list[dict[str, Any]] = []
            if dev_apps >= 3:
                indicators.append({
                    "indicator": "SHARED_LOAN_DEVICE",
                    "severity": "HIGH",
                    "evidence": f"Device {device_token} used by {dev_apps} distinct loan applicants",
                })
            if bank_apps >= 2:
                indicators.append({
                    "indicator": "SHARED_BANK_ACCOUNT",
                    "severity": "HIGH",
                    "evidence": f"Bank account {bank_account_token} linked to {bank_apps} distinct applicants",
                })
            if intro_count >= 5:
                indicators.append({
                    "indicator": "INTRODUCER_CONCENTRATION",
                    "severity": "MEDIUM",
                    "evidence": f"Introducer {introducer_token} referred {intro_count} applications",
                })
            return {
                "shared_device_applicants": dev_apps,
                "shared_bank_applicants": bank_apps,
                "introducer_volume": intro_count,
                "indicators": indicators,
            }

    def get_entity_network(
        self,
        *,
        tenant_id: str,
        entity_id: str,
        depth: int = 2,
        limit: int = 80,
    ) -> dict[str, Any]:
        """Retrieve neighborhood subgraph around any entity ID for exploration and UI visualization."""
        with self._lock:
            g = self._graphs[tenant_id]
            # Find matching node keys for entity_id
            start_nodes = [
                n for n, attrs in g.nodes(data=True) if attrs.get("entity_id") == entity_id
            ]
            if not start_nodes:
                return {
                    "root_entity_id": entity_id,
                    "nodes": [],
                    "edges": [],
                    "summary": {"node_count": 0, "edge_count": 0, "risk_notes": ["No graph history found for entity"]},
                }

            undirected = g.to_undirected(as_view=True)
            visited: set[str] = set(start_nodes)
            frontier: set[str] = set(start_nodes)
            for _ in range(max(1, min(depth, 3))):
                next_frontier: set[str] = set()
                for node in frontier:
                    neighbors = list(undirected.neighbors(node))
                    for nb in neighbors:
                        if nb not in visited and len(visited) < limit:
                            visited.add(nb)
                            next_frontier.add(nb)
                frontier = next_frontier
                if len(visited) >= limit:
                    break

            nodes_out = []
            for nk in visited:
                attrs = g.nodes[nk]
                nodes_out.append({
                    "id": attrs.get("entity_id", nk),
                    "node_key": nk,
                    "type": attrs.get("entity_type", "Entity"),
                    "in_degree": g.in_degree(nk),
                    "out_degree": g.out_degree(nk),
                    "is_root": nk in start_nodes,
                })

            edges_out = []
            seen_edges: set[tuple[str, str, str]] = set()
            for u, v, data in g.edges(data=True):
                if u in visited and v in visited:
                    u_id = g.nodes[u].get("entity_id", u)
                    v_id = g.nodes[v].get("entity_id", v)
                    rel = data.get("relation", "LINKED_TO")
                    sig = (u_id, v_id, f"{rel}:{data.get('transaction_id', '')}")
                    if sig in seen_edges:
                        continue
                    seen_edges.add(sig)
                    edges_out.append({
                        "source": u_id,
                        "target": v_id,
                        "relation": rel,
                        "amount": data.get("amount"),
                        "transaction_id": data.get("transaction_id"),
                        "timestamp": data.get("timestamp"),
                    })

            return {
                "root_entity_id": entity_id,
                "nodes": nodes_out,
                "edges": edges_out[:200],
                "summary": {
                    "node_count": len(nodes_out),
                    "edge_count": min(len(edges_out), 200),
                    "backend": "neo4j+networkx" if self._neo4j_driver else "networkx",
                },
            }

    def detect_suspicious_networks(self, tenant_id: str) -> dict[str, Any]:
        """Identify suspicious banking mule hubs, shared device rings, and insurance payment clusters."""
        with self._lock:
            g = self._graphs[tenant_id]
            mule_hubs = []
            for nk, attrs in g.nodes(data=True):
                if attrs.get("entity_type") == EntityType.ACCOUNT.value:
                    in_senders = {
                        g.nodes[u].get("entity_id")
                        for u, _ in g.in_edges(nk)
                        if g.nodes[u].get("entity_type") == EntityType.ACCOUNT.value
                    }
                    out_receivers = {
                        g.nodes[v].get("entity_id")
                        for _, v in g.out_edges(nk)
                        if g.nodes[v].get("entity_type") == EntityType.ACCOUNT.value
                    }
                    if len(in_senders) >= 4:
                        mule_hubs.append({
                            "account_token": attrs.get("entity_id"),
                            "unique_inbound_senders": len(in_senders),
                            "unique_outbound_receivers": len(out_receivers),
                            "total_degree": g.degree(nk),
                        })
            mule_hubs.sort(key=lambda x: x["unique_inbound_senders"], reverse=True)

            shared_devices = [
                {"device_token": dev, "linked_accounts": len(accts), "accounts": sorted(accts)[:10]}
                for dev, accts in self._device_accounts[tenant_id].items()
                if len(accts) >= 3
            ]
            shared_devices.sort(key=lambda x: x["linked_accounts"], reverse=True)

            insurance_clusters = [
                {
                    "payment_account_token": pay,
                    "linked_claimants": len(claimants),
                    "claimants": sorted(claimants)[:10],
                }
                for pay, claimants in self._payment_claimants[tenant_id].items()
                if len(claimants) >= 2
            ]
            insurance_clusters.sort(key=lambda x: x["linked_claimants"], reverse=True)

            # Sample 3-node cycles in account transfer subgraph
            acct_nodes = [n for n, a in g.nodes(data=True) if a.get("entity_type") == EntityType.ACCOUNT.value]
            sub = nx.DiGraph(g.subgraph(acct_nodes))
            cycles: list[list[str]] = []
            for node in list(sub.nodes())[:250]:
                for nb in sub.successors(node):
                    for nb2 in sub.successors(nb):
                        if nb2 != node and sub.has_edge(nb2, node):
                            cyc = sorted([
                                g.nodes[node]["entity_id"],
                                g.nodes[nb]["entity_id"],
                                g.nodes[nb2]["entity_id"],
                            ])
                            if cyc not in cycles:
                                cycles.append(cyc)
                            if len(cycles) >= 15:
                                break
                    if len(cycles) >= 15:
                        break
                if len(cycles) >= 15:
                    break

            return {
                "mule_hubs": mule_hubs[:15],
                "shared_device_rings": shared_devices[:15],
                "circular_flows": cycles,
                "insurance_payment_clusters": insurance_clusters[:15],
                "graph_stats": {
                    "total_nodes": g.number_of_nodes(),
                    "total_edges": g.number_of_edges(),
                },
            }

    def get_communities_and_centrality(self, tenant_id: str, top_k: int = 12) -> dict[str, Any]:
        """Compute PageRank, betweenness centrality, and Louvain communities (cached per graph snapshot)."""
        with self._lock:
            g = self._graphs[tenant_id]
            sig = (g.number_of_nodes(), g.number_of_edges(), int(top_k))
            cached = self._community_cache.get(tenant_id)
            if cached and cached[0] == sig:
                return cached[1]
            res = compute_centrality_and_communities(g, top_k=top_k)
            self._community_cache[tenant_id] = (sig, res)
            return res

    def get_similar_accounts_node2vec(self, tenant_id: str, account_id: str, top_k: int = 6) -> list[dict[str, Any]]:
        """Retrieve structurally similar accounts using cached sparse-PPMI Node2Vec embeddings."""
        with self._lock:
            g = self._graphs[tenant_id]
            sig = (g.number_of_nodes(), g.number_of_edges())
            cached = self._node2vec_cache.get(tenant_id)
            if cached and cached[0] == sig:
                table = cached[1]
            else:
                table = compute_node2vec_embedding_table(g)
                self._node2vec_cache[tenant_id] = (sig, table)
            if table is None:
                return []
            return rank_similar_accounts_from_table(g, table, target_entity_id=account_id, top_k=top_k)

    def sync_from_db(self, db, tenant_id: str) -> None:
        """Rebuild tenant graph state from persisted database records."""
        from backend.domain.models import (
            BankTransactionRecord,
            InsuranceClaimRecord,
            LoanApplicationRecord,
        )

        self.clear_tenant(tenant_id)
        txs = db.query(BankTransactionRecord).filter(BankTransactionRecord.tenant_id == tenant_id).all()
        for t in txs:
            self.ingest_transaction(
                tenant_id=tenant_id,
                transaction_id=t.transaction_id,
                sender=t.sender_account_token,
                receiver=t.receiver_account_token,
                amount=t.amount,
                timestamp=t.timestamp,
                transaction_type=t.transaction_type,
                payment_channel=t.payment_channel,
                device_token=t.device_token,
                ip_token=t.ip_token,
                merchant_token=t.merchant_token,
                mirror_neo4j=False,
            )
        claims = db.query(InsuranceClaimRecord).filter(InsuranceClaimRecord.tenant_id == tenant_id).all()
        for c in claims:
            self.ingest_claim(
                tenant_id=tenant_id,
                claim_id=c.claim_id,
                policy_token=c.policy_token,
                claimant_token=c.claimant_token,
                provider_token=c.provider_token,
                agent_token=c.agent_token,
                payment_account_token=c.payment_account_token,
                claim_amount=c.claim_amount,
                claim_type=c.claim_type,
                mirror_neo4j=False,
            )
        loans = db.query(LoanApplicationRecord).filter(LoanApplicationRecord.tenant_id == tenant_id).all()
        for ln in loans:
            self.ingest_loan(
                tenant_id=tenant_id,
                application_id=ln.application_id,
                applicant_token=ln.applicant_token,
                device_token=ln.device_token,
                bank_account_token=ln.bank_account_token,
                introducer_token=ln.introducer_token,
                requested_amount=ln.requested_amount,
            )


_graph_store: GraphIntelligenceStore | None = None


def get_graph_store() -> GraphIntelligenceStore:
    global _graph_store
    if _graph_store is None:
        _graph_store = GraphIntelligenceStore()
    return _graph_store
