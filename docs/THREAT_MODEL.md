# Threat Model (STRIDE Summary)

| Threat Category | Risk Scenario | Mitigation in TRUSTGRAPH AI |
|---|---|---|
| **Spoofing** | Forged identity or stolen credentials | Argon2id password hashing, signed JWT expiration, active-user check per request |
| **Tampering** | Malicious event injection or model swap | Strict Pydantic validation, DLQ isolation, promotion gate + RBAC for model approval |
| **Repudiation** | Disputed analyst or compliance action | Mandatory `AuditLog` entries with actor ID, role, request ID, and UTC timestamp |
| **Info Disclosure** | Cross-tenant leakage or PII in logs | Tenant-scoped DB queries, `X-Tenant-ID` verification, automated log PII masking |
| **Denial of Service** | Scoring endpoint flooding | Sliding-window rate limiter (Redis / in-memory), bounded graph traversal depth/limits |
| **Elevation of Privilege** | Analyst approving own STR / Auditor editing cases | Permission-checked dependencies (`require_permission`) tested in `tests/security/` |
| **AI / Agent Misuse** | Prompt injection causing autonomous account freeze | Copilot tools are strictly read-only; human approval gates enforced on case notes/reviews |
