# AI & Model Governance Policy

1. **No Autonomous Enforcement**: TRUSTGRAPH AI never automatically freezes accounts, blocks cards, rejects insurance claims, denies loans, or submits regulatory reports (STR/CTR). All outputs are decision-support risk indicators requiring authorized human review.
2. **Evidence Grounding**: The LangGraph Investigation Copilot uses read-only database and graph tools plus FAISS-indexed official regulatory passages, separating *Established Facts* from *Risk Indicators* and *Missing Information*.
3. **Fairness & Feature Governance**: Protected personal characteristics are excluded from all training and inference schemas.
4. **Promotion Gate & Rollback**: Models cannot be promoted to `APPROVED` unless holdout test accuracy > 85% and precision/recall/F1 >= 80%. Previously approved models remain archived for one-click rollback.
