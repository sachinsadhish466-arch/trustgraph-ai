# TRUSTGRAPH AI — Security & Privacy Audit Report

**Audit Date:** 2026-12-09  
**Automated Security Tests:** `tests/security/test_security_and_isolation.py` + `tests/integration/test_enterprise_readiness_e2e.py` (**All Passing**)

---

## 1. Control Verification Summary

| Domain | Mechanism Audited | Status | Findings & Evidence |
|---|---|---|---|
| **Authentication & Passwords** | Argon2id (`argon2-cffi==25.1.0`) + HS256 JWT (`PyJWT==2.15.1`), 60 min TTL | **VERIFIED** | Passwords hashed with Argon2id; tampered/expired JWTs rejected with `HTTP 401` (`test_unauthenticated_access_rejected`, `test_negative_inputs_tampered_jwt_and_dlq_recovery`). |
| **Frontend Session Storage** | `apps/web/src/lib/api.ts` | **RISK IDENTIFIED** | `trustgraph_token` is persisted in browser `localStorage` rather than `HttpOnly; Secure; SameSite=Strict` cookies. Although zero `dangerouslySetInnerHTML`/`innerHTML`/`eval` sinks exist, `localStorage` remains exposed to any future third-party script XSS. |
| **RBAC Authorization** | 6 roles (`Administrator`, `Fraud Analyst`, `Senior Investigator`, `Risk Manager`, `Compliance Reviewer`, `Auditor`), per-endpoint `require_permission(...)` | **VERIFIED** | Analyst blocked from `models:manage`/`users:manage`; Auditor blocked (`HTTP 403`) from `cases:review` (`test_rbac_privilege_escalation_blocked`, E2E test). |
| **Tenant Isolation** | `tenant_id` scoping on SQLAlchemy queries & `GraphIntelligenceStore` | **VERIFIED** | Cross-tenant read/access to transactions/cases blocked (`test_cross_tenant_isolation`). |
| **Input & Credential Validation** | Pydantic v2 `ConfigDict(extra="forbid")`, raw 13–19 digit card & PAN regex rejection | **VERIFIED** | Unmasked PAN/card tokens rejected with `HTTP 422`; invalid domain & negative/self-transfer transactions rejected (`test_raw_credential_rejection_and_log_masking`). |
| **SQL Injection Protection** | SQLAlchemy ORM parameterized queries (`text("SELECT 1")` only in `/health/ready`) | **VERIFIED** | Full backend scan confirmed zero `f-string` SQL construction or dynamic string interpolation. |
| **XSS & Security Headers** | React JSX auto-escaping + FastAPI `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` | **VERIFIED** | Scan of `apps/web/src` found zero `dangerouslySetInnerHTML` or `innerHTML` calls. |
| **CSRF Protection** | Bearer token in `Authorization` header (not ambient cookie auth) | **VERIFIED** | Header-based Bearer tokens are immune to classic ambient-cookie CSRF; if migrated to cookies later, `SameSite=Strict` + CSRF double-submit tokens will be required. |
| **Rate Limiting** | `SlidingWindowRateLimiter` (`240 req/min` default; Redis sorted-set + thread-safe in-memory fallback) | **VERIFIED** | Burst threshold triggers `HTTP 429` (`test_rate_limiting`). Uses `request.client.host` directly (needs trusted proxy `X-Forwarded-For` handling behind cloud ALBs). |
| **PII Masking & Logs** | `backend/core/logging.py` regex masking + synthetic tokenized IDs | **VERIFIED** | Masks 12–19 digit numbers, PAN (`ABCDE1234F`), emails, and `Bearer` tokens in JSON logs (`test_raw_credential_rejection_and_log_masking`). |
| **Audit Logging** | Append-only `AuditLog` (`USER_LOGIN`, `CSV_INGESTION`, `COPILOT_QUERY`, `CASE_NOTE_ADDED`, `CASE_REVIEW_RECORDED`, `MODEL_*`) | **VERIFIED** | No DELETE/PATCH endpoints exist on `/audit-logs`; `request_id` propagated cleanly. |
| **Secrets Management** | `.env` ignored by Git; `.env.example` template provided | **PARTIALLY VERIFIED** | `config.py` includes fallback dev string `dev-only-change-me-in-production-32chars-min` and `debug=True` default without a startup fail-closed guard blocking `app_env="production"` from booting on default secrets. |
| **File Upload Security** | `POST /api/v1/ingest/{domain}/csv` | **PARTIALLY VERIFIED** | Validates every row via Pydantic and routes bad rows to DLQ, but `await file.read()` reads unbounded bytes into memory without an explicit `max_bytes` size limit or `.csv` extension/formula-injection check. |
| **Dependency Vulnerabilities** | `npm audit --json` in `apps/web` | **PARTIALLY VERIFIED** | **0 critical**, **1 high** + **1 moderate** transitive advisories in `postcss` (`<=8.5.22` bundled via `next@15.5.12`: `GHSA-6g55-p6wh-862q`, `GHSA-r28c-9q8g-f849`, `GHSA-qx2v-qp2m-jg93`, `GHSA-fxqj-rqcc-2cmp`; upstream remediation listed as `next@16.5.1` semver major). Python `pip-audit` was not installed in `.venv`. |
