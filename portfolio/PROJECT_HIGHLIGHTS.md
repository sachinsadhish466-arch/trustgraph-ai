# TRUSTGRAPH AI — Key Engineering Highlights (Recruiter & Hiring Manager Brief)

1. **Zero-Leakage Unseen-Entity & Network Splits (Disjoint-Set Isolation)**
   - Fixed subtle cross-role entity leakage and giant-component collapse across four synthetic financial datasets (`14,200` total records), achieving **`0` cross-partition entity overlap** across all identity, device, IP, provider, agent, payout, and introducer dimensions.
2. **Measured Generalisation Without Test-Set Contamination**
   - Strictly separated `train`, `validation` (model/calibration/threshold selection), and untouched `test` partitions.
   - Banking Fraud (`97.63%` Acc, `90.55%` F1, `0.9882` ROC-AUC), Dormant Reactivation (`99.80%` Acc, `88.89%` F1, `1.0000` ROC-AUC), Insurance Fraud (`98.86%` Acc, `96.47%` F1, `0.9992` ROC-AUC), Lending Anomaly (`96.35%` Acc, `87.58%` F1, `0.9778` ROC-AUC), Hard Overlapping Banking (`94.70%` Acc, `83.00%` F1, `0.9766` ROC-AUC).
3. **Honest Fail-Closed Model Governance**
   - Promotion gates automatically block models below `80%` P/R/F1 (`Money Mule v2.0.0` blocked at `74.04%` precision / `79.79%` F1; `Duplicate Claims v2.0.0` blocked at `70.83%` causal recall) and support single-click registry rollback with immutable audit logs.
4. **Inductive 2-Hop GraphSAGE on External IBM AMLSim (`N=20,000` Unseen Graph)**
   - Improved unseen mixed-network (`20K_fanin200cycle200`) detection from `64.80%` baseline recall -> `75.83%` graph-enhanced LightGBM -> **`80.16%` recall (`91.63%` precision, `85.51%` F1, `97.55%` accuracy, `0.9710` ROC-AUC)** using 2-hop neighborhood aggregation and validation-calibrated hybrid ensembling.
5. **Grounded LangGraph + FAISS RAG Copilot**
   - Read-only evidence retrieval over transactions, claims, graphs, and regulatory documents (RBI, IRDAI, FIU-IND, GNOTHEIA v2), distinguishing verified facts from risk indicators with zero autonomous account freezes or claim rejections.
6. **Security & Enterprise Architecture**
   - Argon2id password hashing, HS256 JWTs, 6-role RBAC, tenant isolation, CSV upload bounds & DLQ handling, security headers, and automated unit/integration/security/performance pytest coverage.
