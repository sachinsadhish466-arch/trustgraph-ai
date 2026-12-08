# Product Requirements Document (PRD)

## Product Vision
TRUSTGRAPH AI enables banks, NBFCs, fintechs, and insurers to detect complex fraud rings earlier, investigate alerts with explainable ML and graph context, and maintain regulatory auditability without autonomous financial enforcement.

## Core Functional Requirements
1. **Multi-Vertical Modularity**: Independent schemas, features, rules, and calibrated models for Banking, Insurance Claims, and Lending/NBFC.
2. **Real-Time & Batch Ingestion**: REST APIs, async event streams, and CSV batch uploads with idempotency, validation, data quality scoring, and DLQ routing.
3. **Graph Intelligence**: Multi-hop entity neighborhood traversal and detection of mule hubs, circular layering, shared device rings, and shared payout clusters.
4. **Explainable ML & Promotion Gates**: Chronological train/val/test evaluation, SHAP local attributions, and mandatory model promotion gate (>85% accuracy, >=80% precision/recall/F1).
5. **Agentic Investigation Copilot**: LangGraph read-only evidence synthesis grounded in database records and FAISS-indexed RBI/IRDAI/FIU-IND policies, gated by human approval.
6. **RBAC & Tenant Isolation**: Six enterprise roles (`Administrator`, `Fraud Analyst`, `Senior Investigator`, `Risk Manager`, `Compliance Reviewer`, `Auditor`) with strict tenant scoping and immutable audit trails.
