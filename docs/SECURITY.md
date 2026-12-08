# Security Architecture

## Controls Implemented
1. **Authentication**: JWT (`PyJWT`, configurable secret & expiry) paired with Argon2id (`argon2-cffi`) password hashing.
2. **RBAC**: Granular permission enforcement across 6 roles (`Administrator`, `Fraud Analyst`, `Senior Investigator`, `Risk Manager`, `Compliance Reviewer`, `Auditor`).
3. **Tenant Isolation**: Every domain table carries `tenant_id`. Queries scope strictly to `user.tenant_id`, and `X-Tenant-ID` mismatch returns `403 Forbidden`.
4. **Input Validation & Credential Protection**: Strict Pydantic v2 `extra="forbid"` schemas reject negative amounts, invalid enums, and raw 13–19 digit card or PAN patterns.
5. **Log Redaction**: `JsonFormatter` masks PAN, card numbers, emails, and bearer tokens before writing logs.
6. **Rate Limiting & Security Headers**: Sliding-window rate limiter (`429 Too Many Requests`), CORS allowlist, `X-Content-Type-Options: nosniff`, and `X-Frame-Options: DENY`.
7. **Immutable Audit Trail**: Logins, case notes, assignments, reviewer dispositions, model promotions/rollbacks, user changes, and setting updates are recorded in `audit_logs` with `request_id`.
