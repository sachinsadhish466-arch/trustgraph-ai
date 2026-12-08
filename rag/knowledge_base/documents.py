"""Curated RBI, FIU-IND, IRDAI, and Enterprise Financial Crime policy documents with provenance metadata."""

from typing import Any

POLICY_DOCUMENTS: list[dict[str, Any]] = [
    {
        "doc_id": "RBI-KYC-2024-01",
        "title": "RBI Master Direction — Know Your Customer (KYC) & AML/CFT Transaction Monitoring",
        "regulator": "RBI",
        "publication_date": "2024-01-04",
        "version": "v2024.1",
        "domain": "banking",
        "source": "Reserve Bank of India Master Direction DBR.AML.BC.No.81/14.01.001/2015-16 (Updated 2024)",
        "content": (
            "Regulated entities must maintain ongoing due diligence on customer accounts and monitor "
            "transactions inconsistent with the customer profile. Unusual patterns including rapid movement "
            "of funds across newly added beneficiaries, dormant account reactivation with high-value transfers, "
            "and fan-in/fan-out mule hubs must be flagged for alert review by authorized AML analysts. "
            "Automated alerts are risk indicators and do not independently establish guilt or mandate unilateral account closure without due process."
        ),
    },
    {
        "doc_id": "RBI-PAY-2023-02",
        "title": "RBI Digital Payment Security & UPI Velocity Risk Controls",
        "regulator": "RBI",
        "publication_date": "2023-08-18",
        "version": "v2023.2",
        "domain": "banking",
        "source": "RBI Master Direction on Digital Payment Security Controls",
        "content": (
            "Payment System Operators and banks must monitor abnormal transaction velocity, sudden spikes "
            "above historical customer spend baselines, shared device fingerprints across multiple unrelated accounts, "
            "and rapid pass-through transfers via UPI P2P or IMPS rails. High-risk anomalies should trigger "
            "step-up verification or human analyst review while maintaining clear audit logs."
        ),
    },
    {
        "doc_id": "FIU-IND-STR-2024-03",
        "title": "FIU-IND Suspicious Transaction Reporting (STR) & PMLA Compliance Guidelines",
        "regulator": "FIU-IND",
        "publication_date": "2024-03-12",
        "version": "v2024.3",
        "domain": "banking",
        "source": "Financial Intelligence Unit - India (PMLA Rules 2005 & Red Flag Indicators)",
        "content": (
            "Under the Prevention of Money Laundering Act (PMLA), Principal Officers and Compliance Reviewers "
            "must evaluate alerted accounts for circular layering, structuring below reporting thresholds, "
            "and unexplained money-mule networks. Filing an STR with FIU-IND requires formal review and "
            "approval by an authorized Compliance Reviewer or Principal Officer. AI systems must never "
            "autonomously submit STRs or disclose investigation status to subjects (tipping-off prohibition)."
        ),
    },
    {
        "doc_id": "IRDAI-FRAUD-2023-04",
        "title": "IRDAI Insurance Fraud Monitoring & Special Investigation Unit (SIU) Framework",
        "regulator": "IRDAI",
        "publication_date": "2023-11-20",
        "version": "v2023.4",
        "domain": "insurance",
        "source": "Insurance Regulatory and Development Authority of India — Fraud Monitoring Guidelines",
        "content": (
            "Insurers must classify potential fraud indicators into internal, policyholder, and intermediary/provider "
            "categories. Key red flags include duplicate supporting document hashes across claims, suspiciously early "
            "claims shortly after policy inception, shared payout bank accounts across unrelated claimants, and "
            "collusive clusters between agents and hospitals or repair garages. Claims flagged by analytics must be "
            "referred to an authorized SIU investigator or claims reviewer; automated rejection without human review is prohibited."
        ),
    },
    {
        "doc_id": "RBI-DL-2023-05",
        "title": "RBI Digital Lending & NBFC Credit Risk Governance Guidelines",
        "regulator": "RBI",
        "publication_date": "2023-09-02",
        "version": "v2023.5",
        "domain": "lending",
        "source": "RBI Guidelines on Digital Lending & NBFC Scale-Based Regulation",
        "content": (
            "NBFCs and regulated lenders must detect repeated rapid loan applications, identity-to-bank-account "
            "inconsistencies, reused KYC document hashes, and concentrated intermediary/introducer fraud rings. "
            "Credit and fraud scoring models must comply with fairness governance and must never use protected "
            "personal characteristics as predictors. Adverse decisions require documented human underwriter verification."
        ),
    },
    {
        "doc_id": "TG-GOV-2026-06",
        "title": "TRUSTGRAPH AI Human-in-the-Loop & Evidence Grounding Standard",
        "regulator": "INTERNAL_GOVERNANCE",
        "publication_date": "2026-01-15",
        "version": "v1.0",
        "domain": "all",
        "source": "TRUSTGRAPH Enterprise Model & AI Governance Policy",
        "content": (
            "All investigation summaries produced by the AI Investigation Copilot must explicitly distinguish "
            "established database facts from statistical risk indicators and network hypotheses. "
            "Material actions—including account restrictions, claim holds, escalation to SIU, or regulatory filings—"
            "require explicit human reviewer approval recorded in the immutable audit trail."
        ),
    },
]
