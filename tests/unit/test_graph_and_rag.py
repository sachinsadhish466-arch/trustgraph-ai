"""Unit tests for Graph Intelligence engine and FAISS Policy RAG retrieval."""

from datetime import datetime, timezone

from graph.store import GraphIntelligenceStore
from rag.retrieval.vector_store import PolicyVectorStore


def test_graph_mule_cycle_and_subgraph():
    g = GraphIntelligenceStore()
    tid = "tenant-test-graph"
    now = datetime.now(timezone.utc)

    # Create fan-in to acct_mule + circular A->B->C->A + shared device
    for idx in range(5):
        g.ingest_transaction(
            tenant_id=tid,
            transaction_id=f"tx_in_{idx}",
            sender=f"acct_src_{idx}",
            receiver="acct_mule",
            amount=25000.0,
            timestamp=now,
            transaction_type="UPI_P2P",
            payment_channel="MOBILE_APP",
            device_token="dev_shared_99",
            ip_token="ip_shared_99",
            mirror_neo4j=False,
        )

    # Cycle: acct_mule -> acct_b -> acct_c -> acct_mule
    g.ingest_transaction(
        tenant_id=tid, transaction_id="tx_c1", sender="acct_mule", receiver="acct_b",
        amount=90000.0, timestamp=now, transaction_type="IMPS", payment_channel="API_GATEWAY", mirror_neo4j=False
    )
    g.ingest_transaction(
        tenant_id=tid, transaction_id="tx_c2", sender="acct_b", receiver="acct_c",
        amount=88000.0, timestamp=now, transaction_type="IMPS", payment_channel="API_GATEWAY", mirror_neo4j=False
    )

    sig = g.get_banking_signals(
        tenant_id=tid,
        sender="acct_c",
        receiver="acct_mule",
        device_token="dev_shared_99",
        ip_token="ip_shared_99",
    )
    assert sig["receiver_unique_senders"] == 5
    assert sig["shared_device_accounts"] == 5
    assert sig["cycle_detected"] == 1
    names = {ind["indicator"] for ind in sig["indicators"]}
    assert "MULE_FAN_IN_HUB" in names
    assert "SHARED_DEVICE_CLUSTER" in names
    assert "CIRCULAR_FUND_FLOW" in names

    net = g.get_entity_network(tenant_id=tid, entity_id="acct_mule", depth=2, limit=50)
    assert net["summary"]["node_count"] >= 7
    assert any(n["id"] == "acct_mule" and n["is_root"] for n in net["nodes"])


def test_faiss_policy_retrieval_with_metadata():
    vs = PolicyVectorStore()
    res = vs.search("money mule STR FIU-IND compliance review", domain="banking", top_k=3)
    assert len(res) >= 1
    doc_ids = [r["doc_id"] for r in res]
    assert any("FIU-IND" in d or "RBI" in d for d in doc_ids)
    for r in res:
        assert "publication_date" in r
        assert "version" in r
        assert "source" in r
