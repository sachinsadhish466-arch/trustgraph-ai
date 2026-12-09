"""LangGraph Agentic AI Investigation Copilot with read-only tools, FAISS RAG, and human approval gates."""

from typing import Any, TypedDict

import httpx
from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.logging import get_logger
from backend.domain.models import (
    BankTransactionRecord,
    InsuranceClaimRecord,
    InvestigationCase,
    LoanApplicationRecord,
    RiskAssessmentRecord,
)
from graph.store import get_graph_store
from rag.retrieval.vector_store import get_gnotheia_context_store, get_policy_vector_store

logger = get_logger(__name__)


class CopilotState(TypedDict, total=False):
    tenant_id: str
    question: str
    case_id: str | None
    domain: str | None
    entity_id: str | None
    intent: str
    tools_invoked: list[str]
    established_facts: list[str]
    risk_indicators: list[str]
    missing_information: list[str]
    graph_summary: dict[str, Any]
    policy_citations: list[dict[str, Any]]
    answer: str
    requires_human_approval: bool
    recommended_human_action: str


def _classify_intent(state: CopilotState) -> CopilotState:
    q = state["question"].lower()
    domain = state.get("domain")
    if not domain:
        if any(k in q for k in ("claim", "hospital", "garage", "policy", "irdai", "siu")):
            domain = "insurance"
        elif any(k in q for k in ("loan", "nbfc", "applicant", "introducer", "income")):
            domain = "lending"
        else:
            domain = "banking"

    if any(k in q for k in ("rbi", "irdai", "fiu", "str", "policy", "regulation", "compliance", "guideline")):
        intent = "policy_and_compliance_investigation"
    elif domain == "insurance":
        intent = "insurance_claim_investigation"
    elif domain == "lending":
        intent = "lending_risk_investigation"
    else:
        intent = "banking_fraud_investigation"

    return {"domain": domain, "intent": intent}


def _retrieve_evidence_node(db: Session):
    """Build LangGraph evidence-retrieval node bound to tenant-scoped DB session (read-only tools)."""

    def _node(state: CopilotState) -> CopilotState:
        tenant_id = state["tenant_id"]
        case_id = state.get("case_id")
        entity_id = state.get("entity_id")
        domain = state.get("domain") or "banking"
        question = state["question"]

        tools_invoked: list[str] = []
        facts: list[str] = []
        indicators: list[str] = []
        missing: list[str] = []
        graph_summary: dict[str, Any] = {}

        # Tool 1: Fetch case & linked risk assessment (read-only)
        case_obj: InvestigationCase | None = None
        asmt_obj: RiskAssessmentRecord | None = None
        if case_id:
            tools_invoked.append("fetch_case_and_assessment")
            case_obj = (
                db.query(InvestigationCase)
                .filter(InvestigationCase.tenant_id == tenant_id, InvestigationCase.case_id == case_id)
                .first()
            )
            if case_obj:
                domain = case_obj.domain
                entity_id = entity_id or case_obj.primary_entity_id
                facts.append(
                    f"Case {case_obj.case_id} ({case_obj.domain.upper()}) status={case_obj.status}, "
                    f"priority={case_obj.priority}, primary_entity={case_obj.primary_entity_id}, "
                    f"subject={case_obj.subject_token}."
                )
                asmt_obj = (
                    db.query(RiskAssessmentRecord)
                    .filter(
                        RiskAssessmentRecord.tenant_id == tenant_id,
                        RiskAssessmentRecord.assessment_id == case_obj.assessment_id,
                    )
                    .first()
                )
            else:
                missing.append(f"Case ID '{case_id}' was not found in tenant '{tenant_id}'.")

        if entity_id and asmt_obj is None:
            tools_invoked.append("read_risk_assessments")
            asmt_obj = (
                db.query(RiskAssessmentRecord)
                .filter(
                    RiskAssessmentRecord.tenant_id == tenant_id,
                    (RiskAssessmentRecord.entity_id == entity_id)
                    | (RiskAssessmentRecord.subject_token == entity_id),
                )
                .order_by(RiskAssessmentRecord.assessment_timestamp.desc())
                .first()
            )

        if asmt_obj:
            indicators.append(
                f"Risk Assessment {asmt_obj.assessment_id}: score={asmt_obj.risk_score}/100 ({asmt_obj.risk_band}), "
                f"calibrated_ml_prob={asmt_obj.model_probability}, anomaly_score={asmt_obj.anomaly_score}, "
                f"model={asmt_obj.model_version}."
            )
            for r in asmt_obj.matched_rules or []:
                indicators.append(f"Rule Triggered [{r.get('rule_id')}]: {r.get('name')} — {r.get('description')}")
            for g in asmt_obj.graph_risk_indicators or []:
                indicators.append(f"Graph Signal [{g.get('indicator')}]: {g.get('evidence')}")
        else:
            indicators.append("No prior risk assessment record found for the specified entity/case.")

        # Tool 2: Fetch domain records (read-only)
        target_subject = (case_obj.subject_token if case_obj else None) or entity_id
        if domain == "banking" and target_subject:
            tools_invoked.append("fetch_transaction_history")
            txs = (
                db.query(BankTransactionRecord)
                .filter(
                    BankTransactionRecord.tenant_id == tenant_id,
                    (BankTransactionRecord.transaction_id == entity_id)
                    | (BankTransactionRecord.sender_account_token == target_subject)
                    | (BankTransactionRecord.receiver_account_token == target_subject),
                )
                .order_by(BankTransactionRecord.timestamp.desc())
                .limit(10)
                .all()
            )
            if txs:
                total_amt = round(sum(t.amount for t in txs), 2)
                facts.append(
                    f"Retrieved {len(txs)} banking transaction record(s) involving {target_subject}; "
                    f"recent volume INR {total_amt:,.2f}. Latest: {txs[0].transaction_id} "
                    f"({txs[0].sender_account_token} -> {txs[0].receiver_account_token}, "
                    f"INR {txs[0].amount:,.2f} via {txs[0].transaction_type})."
                )
            else:
                missing.append(f"No banking transaction history found for '{target_subject}'.")

        elif domain == "insurance" and (entity_id or target_subject):
            tools_invoked.append("fetch_claim_information")
            claims = (
                db.query(InsuranceClaimRecord)
                .filter(
                    InsuranceClaimRecord.tenant_id == tenant_id,
                    (InsuranceClaimRecord.claim_id == entity_id)
                    | (InsuranceClaimRecord.claimant_token == target_subject),
                )
                .order_by(InsuranceClaimRecord.submission_date.desc())
                .limit(5)
                .all()
            )
            if claims:
                c = claims[0]
                facts.append(
                    f"Claim {c.claim_id}: type={c.claim_type}, amount=INR {c.claim_amount:,.2f}, "
                    f"policy={c.policy_token}, provider={c.provider_token}, agent={c.agent_token}, "
                    f"payment_account={c.payment_account_token}, doc_hashes={len(c.supporting_document_hashes or [])}."
                )
            else:
                missing.append(f"No insurance claim records found for '{entity_id or target_subject}'.")

        elif domain == "lending" and (entity_id or target_subject):
            tools_invoked.append("fetch_loan_details")
            loans = (
                db.query(LoanApplicationRecord)
                .filter(
                    LoanApplicationRecord.tenant_id == tenant_id,
                    (LoanApplicationRecord.application_id == entity_id)
                    | (LoanApplicationRecord.applicant_token == target_subject),
                )
                .order_by(LoanApplicationRecord.application_timestamp.desc())
                .limit(5)
                .all()
            )
            if loans:
                ln = loans[0]
                facts.append(
                    f"Loan Application {ln.application_id}: type={ln.loan_type}, "
                    f"requested_amount=INR {ln.requested_amount:,.2f}, income_band={ln.income_band}, "
                    f"device={ln.device_token}, bank_account={ln.bank_account_token}, introducer={ln.introducer_token}."
                )
            else:
                missing.append(f"No loan application records found for '{entity_id or target_subject}'.")

        # Tool 3: Query Graph Relationships (read-only)
        graph_target = (case_obj.subject_token if case_obj else None) or entity_id
        if graph_target:
            tools_invoked.append("query_graph_relationships")
            net = get_graph_store().get_entity_network(tenant_id=tenant_id, entity_id=graph_target, depth=2, limit=40)
            graph_summary = net["summary"]
            if net["nodes"]:
                facts.append(
                    f"Entity graph neighborhood for {graph_target}: {net['summary']['node_count']} connected nodes "
                    f"and {net['summary']['edge_count']} edges."
                )
            else:
                missing.append(f"No entity graph connections recorded yet for '{graph_target}'.")

        # Tool 4: Search Official Policy Knowledge Base (FAISS RAG)
        tools_invoked.append("search_policy_documents")
        citations = get_policy_vector_store().search(question, domain=domain, top_k=3)

        # Tool 5: Retrieve GNOTHEIA insurance claim scenarios & policy rules when domain is insurance
        if domain == "insurance":
            g_store = get_gnotheia_context_store()
            if g_store.stats()["available"]:
                tools_invoked.append("search_gnotheia_insurance_contexts")
                g_matches = g_store.search(question, top_k=2)
                for gm in g_matches:
                    indicators.append(
                        f"GNOTHEIA reference pattern [{gm['doc_id']}] ({gm['note']}): "
                        f"{gm['rules_count']} claim rules matched (score={gm['relevance_score']})."
                    )

        return {
            "domain": domain,
            "tools_invoked": tools_invoked,
            "established_facts": facts,
            "risk_indicators": indicators,
            "missing_information": missing,
            "graph_summary": graph_summary,
            "policy_citations": citations,
        }

    return _node


def _validate_and_synthesize(state: CopilotState) -> CopilotState:
    settings = get_settings()
    facts = state.get("established_facts", [])
    indicators = state.get("risk_indicators", [])
    missing = state.get("missing_information", [])
    citations = state.get("policy_citations", [])
    domain = state.get("domain", "banking")

    recommended_action = (
        "Authorized Senior Investigator / Compliance Reviewer must verify supporting documents "
        "and record formal disposition in Case Management before any hold or regulatory filing."
    )

    grounded_context = (
        "ESTABLISHED FACTS:\n" + ("\n".join(f"- {x}" for x in facts) if facts else "- None retrieved.") + "\n\n"
        "RISK INDICATORS & HYPOTHESES (NOT CONCLUSIVE PROOF):\n"
        + ("\n".join(f"- {x}" for x in indicators) if indicators else "- None retrieved.")
        + "\n\nMISSING INFORMATION:\n"
        + ("\n".join(f"- {x}" for x in missing) if missing else "- None identified.")
        + "\n\nPOLICY CITATIONS:\n"
        + "\n".join(f"- [{c['doc_id']} | {c['regulator']} | {c['version']}]: {c['excerpt']}" for c in citations)
    )

    # Optional external LLM synthesis (Gemini / OpenAI) with strict fallback to deterministic synthesizer
    llm_answer: str | None = None
    if settings.llm_provider == "gemini" and settings.gemini_api_key:
        try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{settings.gemini_model}:generateContent?key={settings.gemini_api_key}"
            )
            prompt = (
                "You are the TRUSTGRAPH AI Financial Crime Investigation Copilot. "
                "Synthesize a concise, grounded investigation brief using ONLY the facts, risk indicators, "
                "missing information, and policy citations below. Never invent records or citations.\n\n"
                f"Question: {state['question']}\n\n{grounded_context}"
            )
            resp = httpx.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=15.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                llm_answer = data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as exc:
            logger.warning(f"Gemini synthesis fallback to deterministic grounded mode: {exc}")

    elif settings.llm_provider == "openai" and settings.openai_api_key:
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                json={
                    "model": settings.openai_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are the TRUSTGRAPH AI Investigation Copilot. Use ONLY provided facts and citations. "
                                "Distinguish established facts from risk indicators. Never invent IDs."
                            ),
                        },
                        {"role": "user", "content": f"Question: {state['question']}\n\n{grounded_context}"},
                    ],
                    "temperature": 0.1,
                },
                timeout=15.0,
            )
            if resp.status_code == 200:
                llm_answer = resp.json()["choices"][0]["message"]["content"]
        except Exception as exc:
            logger.warning(f"OpenAI synthesis fallback to deterministic grounded mode: {exc}")

    if llm_answer is None:
        citation_lines = "\n".join(
            f"- **{c['doc_id']}** ({c['regulator']}, {c['version']}, {c['publication_date']}): {c['title']}"
            for c in citations
        )
        llm_answer = (
            f"### Investigation Brief ({domain.upper()})\n\n"
            f"**1. Established Facts (Database & Graph Records)**\n"
            + ("\n".join(f"- {x}" for x in facts) if facts else "- No matching entity records retrieved.")
            + "\n\n**2. Risk Indicators & Hypotheses (Require Human Verification)**\n"
            + ("\n".join(f"- {x}" for x in indicators) if indicators else "- No risk indicators triggered.")
            + "\n\n**3. Information Gaps / Missing Records**\n"
            + ("\n".join(f"- {x}" for x in missing) if missing else "- No critical data gaps detected for retrieved scope.")
            + f"\n\n**4. Regulatory & Policy References**\n{citation_lines}\n\n"
            f"**5. Governance & Approval Gate**\n- {recommended_action}"
        )

    return {
        "answer": llm_answer,
        "requires_human_approval": True,
        "recommended_human_action": recommended_action,
    }


def run_investigation_copilot(
    db: Session,
    *,
    tenant_id: str,
    question: str,
    case_id: str | None = None,
    domain: str | None = None,
    entity_id: str | None = None,
) -> dict[str, Any]:
    """Compile and execute the LangGraph investigation workflow."""
    workflow = StateGraph(CopilotState)
    workflow.add_node("classify_intent", _classify_intent)
    workflow.add_node("retrieve_evidence", _retrieve_evidence_node(db))
    workflow.add_node("synthesize_response", _validate_and_synthesize)

    workflow.set_entry_point("classify_intent")
    workflow.add_edge("classify_intent", "retrieve_evidence")
    workflow.add_edge("retrieve_evidence", "synthesize_response")
    workflow.add_edge("synthesize_response", END)

    app = workflow.compile()
    final_state = app.invoke(
        {
            "tenant_id": tenant_id,
            "question": question,
            "case_id": case_id,
            "domain": domain,
            "entity_id": entity_id,
        }
    )

    return {
        "intent": final_state.get("intent"),
        "domain": final_state.get("domain"),
        "tools_invoked": final_state.get("tools_invoked", []),
        "established_facts": final_state.get("established_facts", []),
        "risk_indicators": final_state.get("risk_indicators", []),
        "missing_information": final_state.get("missing_information", []),
        "policy_citations": final_state.get("policy_citations", []),
        "answer": final_state.get("answer", ""),
        "requires_human_approval": final_state.get("requires_human_approval", True),
        "recommended_human_action": final_state.get("recommended_human_action", ""),
    }
