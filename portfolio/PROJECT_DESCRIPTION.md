# TRUSTGRAPH AI — Portfolio Project Description

## Project Title
**TRUSTGRAPH AI** — Enterprise Financial Crime Intelligence, Graph Analytics & Explainable Risk Decision Platform

**Tagline:** *Detect Earlier. Investigate Smarter. Protect Every Transaction.*

## Problem Statement
Financial institutions (banks, NBFCs, fintechs, insurers) face coordinated multi-hop financial crime—money-mule networks, rapid onward layering, dormant account takeovers, duplicate/collusive insurance claims, and repeated/introducer-ring loan applications—that bypass row-level rule filters. Simultaneously, analysts face high false-positive queues without entity relationship context or regulatory evidence grounding.

## Engineering Solution
TRUSTGRAPH AI unifies three independently configured domain pipelines (**Banking & AML**, **Insurance Claims**, **Lending & NBFC**) over shared enterprise infrastructure:
1. **Strict Zero-Leakage Data Foundation:** Deterministic cohort-isolated synthetic Parquet datasets (`banking_v1`, `insurance_v1`, `lending_v1`, `hard_banking_v1`) partitioned via Disjoint-Set connected-component entity isolation (`0` overlap across accounts, devices, IPs, providers, agents, payout accounts, introducers) and locked with SHA-256 manifests.
2. **Hybrid ML + Causal Graph Scoring Engine:** Combines LightGBM, XGBoost, Isolation Forest anomaly detection, domain rules, SHAP local attribution, and temporal (`cutoff_ts`) NetworkX/Neo4j graph signals, plus inductive 2-hop GraphSAGE aggregation evaluated on IBM AMLSim (`20K_fanin200cycle200`).
3. **Model Risk & Promotion Governance:** Enforces mandatory `>85%` accuracy and `>=80%` precision/recall/F1 gates, validation-only Isotonic calibration and threshold tuning, MLflow experiment tracking, SciPy KS drift checks, and registry rollback.
4. **Grounded Agentic Investigation Copilot:** LangGraph workflow combining read-only SQL/graph retrieval with FAISS regulatory & GNOTHEIA v2 RAG citations under mandatory human-in-the-loop approval.
5. **Full-Stack Enterprise Web Console:** Next.js 15 / React 19 / TypeScript UI connected to a FastAPI backend with Argon2id authentication, 6-role RBAC, tenant isolation, PII masking, Prometheus metrics, and audit trails.

## Explicit Non-Production Boundary
TRUSTGRAPH AI is an independent portfolio engineering demonstrator running on synthetic and research benchmark datasets. It must not be used directly for real financial decisions without institutional validation, legal/compliance review, vault KMS integration, and production hardening.
