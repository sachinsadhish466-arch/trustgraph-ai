# TRUSTGRAPH AI — LinkedIn Launch Post Draft (For Manual Review & Publishing)

Over the past several weeks, I built **TRUSTGRAPH AI**, an end-to-end financial crime intelligence, graph analytics, and explainable investigation platform spanning **Banking (UPI/IMPS/NEFT/RTGS & AML), Insurance Claims, and Lending/NBFC** workflows using synthetic datasets.

### Why I Built It
Traditional fraud detection pipelines often evaluate transactions in isolation using static thresholds. In real financial crime patterns—such as money-mule fan-in/fan-out rings, circular layering, insurance provider-agent collusion, and coordinated loan introducer networks—signals only emerge when you connect accounts, devices, IPs, beneficiaries, policies, payout accounts, and documents into a temporal entity graph.

### What Is Actually Implemented
- **Hybrid ML + Causal Graph Intelligence:** LightGBM, XGBoost, Random Forest, Logistic Regression, Isolation Forest anomaly scoring, Isotonic probability calibration, SHAP local explanations, and strict `cutoff_ts` temporal graph filtering (`NetworkX` with optional `Neo4j`).
- **Validation Integrity & Leakage Audits (Phase 1 / 1B / 1C):** Reconstructed multi-cohort synthetic generators and enforced joint connected-component entity isolation (`0` cross-partition overlap across accounts, devices, IPs, providers, agents, payout accounts, and introducers), persisting `14,200` versioned Parquet source records + `12` isolated splits verified by `16` SHA-256 checksums.
- **Honest Model Acceptance Governance:** Automated promotion gates enforce `>85%` accuracy and `>=80%` precision/recall/F1. Models meeting gates (`Banking Fraud` `90.55%` F1, `Dormant Reactivation` `88.89%` F1, `Insurance Fraud` `96.47%` F1, `Lending Anomaly` `87.58%` F1, `Hard Overlapping Banking` `83.00%` F1) promote; models below threshold (`Money Mule v2.0.0` `79.79%` F1 / `74.04%` Precision, `Duplicate Claims v2.0.0` `70.83%` Recall, zero-shot dormant without labeled examples) remain **honestly blocked** in the registry.
- **External Unseen Graph Benchmark (IBM AMLSim):** Adding inductive 2-hop GraphSAGE neighborhood aggregation + validation-calibrated hybrid scoring pushed unseen mixed-network detection on `20K_fanin200cycle200` (`N=20,000`) to `97.55%` accuracy, `91.63%` precision, `80.16%` recall (`0.8551` F1, `0.9710` ROC-AUC).
- **Agentic Investigation Copilot (LangGraph + FAISS RAG):** Read-only tenant-scoped DB/graph retrieval + RBI/IRDAI/FIU-IND & GNOTHEIA v2 RAG citations with mandatory human-approval gates (never auto-freezes accounts or denies claims).
- **Full-Stack Enterprise Console:** `19` wired Next.js/TypeScript/Tailwind routes backed by `37` FastAPI endpoints, Argon2id JWT auth, 6-role RBAC, PII masking, rate limiting, and immutable audit logs.

*(Note: All evaluations and demos run strictly on synthetic and public research benchmark data for portfolio engineering demonstration—not production bank data.)*

**GitHub Repository:** https://github.com/sachinsadhish466-arch/trustgraph-ai
<!-- Add verified public Vercel URL below once deployed manually -->

#AIEngineering #MachineLearning #DataScience #FraudDetection #FinancialCrime #GraphAI #GenerativeAI #LLM #RAG #AgenticAI #FinTech #MLOps #Python #PortfolioProject
