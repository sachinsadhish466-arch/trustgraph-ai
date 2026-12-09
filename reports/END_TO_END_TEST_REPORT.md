# TRUSTGRAPH AI — End-to-End Test Report

**Execution Date:** 2026-12-09  
**Command:** `.\.venv\Scripts\python.exe -m pytest -v`  
**Result:** **`25 passed, 40 warnings in 108.36s` (0 failed, 0 skipped)**

---

## 1. End-to-End Scenarios Verified

### Suite A: Full Investigation Lifecycle (`tests/integration/test_enterprise_readiness_e2e.py::test_enterprise_full_e2e_investigation_lifecycle`)
1. **Authentication:** Logged in as `Senior Investigator` and `Auditor` (`POST /api/v1/auth/login` -> `200 OK`).
2. **Transaction Ingestion & Scoring:** Submitted 5 fan-in transfers to `acct_e2e_mule_hub_99` + rapid IMPS onward transfer with `Idempotency-Key` -> verified `200 OK`, SHAP attribution dict, `0–100` score, and identical cached response on idempotency replay.
3. **Network & Community Investigation:** Retrieved neighborhood subgraph (`>=6` nodes) via `GET /api/v1/accounts/{id}/network` and modularity communities via `GET /api/v1/graph/communities`.
4. **RAG Copilot Retrieval:** Queried `POST /api/v1/copilot/chat` attached to case -> verified `requires_human_approval=True`, `>=1` regulatory `policy_citations`, and `search_policy_documents` tool invocation.
5. **Case Notes, RBAC Guard & Human Review:** Added note (`POST /api/v1/cases/{id}/notes`), verified `Auditor` review attempt blocked with `HTTP 403`, and recorded formal disposition (`ESCALATE_TO_COMPLIANCE`, status `ESCALATED`) as `Senior Investigator`.
6. **Audit Log Verification:** Confirmed `GET /api/v1/audit-logs` recorded `USER_LOGIN`, `COPILOT_QUERY`, `CASE_NOTE_ADDED`, and `CASE_REVIEW_RECORDED`.

### Suite B: Negative Inputs, Authorization Failures & DLQ Recovery (`test_negative_inputs_tampered_jwt_and_dlq_recovery`)
- Tampered JWT signature -> `HTTP 401`.
- Unsupported CSV ingestion domain (`crypto`) -> `HTTP 400`.
- Self-transfer transaction (`sender == receiver`) -> `HTTP 422`.
- Invalid event into `StreamingEventPipeline` -> routed to `DeadLetterEvent` (`status="DLQ"`, `dlq_count=1`), followed immediately by clean recovery (`status="PROCESSED"`, `processed=1`) on valid payload.

---

## 2. Full Pytest Inventory (25/25 Passed)

| Category | Tests Count | Scope Covered | Outcome |
|---|---:|---|---|
| Integration & E2E | 6 | Banking E2E, Insurance + Lending E2E, CSV + Registry, Gate Block + Rollback, Full Lifecycle + Audit, Tampered JWT + DLQ Recovery | **6 PASSED** |
| Security & Isolation | 5 | Unauthenticated access, RBAC escalation, Cross-tenant isolation, PAN/Card rejection & log masking, Rate limiting (`429`) | **5 PASSED** |
| Unit: Features, Rules & Governance | 9 | Causal banking features, Insurance/Lending fairness allowlists, Rules & Gate, Zero fraud-entity overlap (`0`), Separated credit default, Post-decision/protected rejection, Graph `cutoff_ts` out-of-order isolation, Hard benchmark zero-overlap, Val-only calibration & high-acc gate block | **9 PASSED** |
| Unit: Graph & RAG | 4 | Mule/cycle subgraph, FAISS policy RAG metadata, PageRank/Communities/Node2Vec, GNOTHEIA v2 context index & missing fallback | **4 PASSED** |
| Performance | 1 | Scoring, graph traversal, and RAG latency assertions (`test_scoring_graph_and_rag_latency_benchmarks`) | **1 PASSED** |
