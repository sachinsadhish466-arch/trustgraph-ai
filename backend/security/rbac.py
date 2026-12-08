"""Role-Based Access Control (RBAC) and FastAPI authentication dependencies."""

from dataclasses import dataclass
from typing import Iterable

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.domain.models import User
from backend.security.auth import decode_access_token

ROLE_ADMINISTRATOR = "Administrator"
ROLE_FRAUD_ANALYST = "Fraud Analyst"
ROLE_SENIOR_INVESTIGATOR = "Senior Investigator"
ROLE_RISK_MANAGER = "Risk Manager"
ROLE_COMPLIANCE_REVIEWER = "Compliance Reviewer"
ROLE_AUDITOR = "Auditor"

ALL_ROLES = {
    ROLE_ADMINISTRATOR,
    ROLE_FRAUD_ANALYST,
    ROLE_SENIOR_INVESTIGATOR,
    ROLE_RISK_MANAGER,
    ROLE_COMPLIANCE_REVIEWER,
    ROLE_AUDITOR,
}

# Granular permission mapping per role
ROLE_PERMISSIONS: dict[str, set[str]] = {
    ROLE_ADMINISTRATOR: {
        "read:all",
        "score:events",
        "ingest:events",
        "cases:read",
        "cases:write",
        "cases:review",
        "cases:assign",
        "models:read",
        "models:manage",
        "users:manage",
        "audit:read",
        "settings:manage",
        "copilot:use",
        "dq:read",
    },
    ROLE_FRAUD_ANALYST: {
        "read:all",
        "score:events",
        "ingest:events",
        "cases:read",
        "cases:write",
        "models:read",
        "copilot:use",
        "dq:read",
    },
    ROLE_SENIOR_INVESTIGATOR: {
        "read:all",
        "score:events",
        "ingest:events",
        "cases:read",
        "cases:write",
        "cases:review",
        "cases:assign",
        "models:read",
        "copilot:use",
        "dq:read",
    },
    ROLE_RISK_MANAGER: {
        "read:all",
        "score:events",
        "cases:read",
        "cases:write",
        "cases:review",
        "cases:assign",
        "models:read",
        "models:manage",
        "settings:manage",
        "audit:read",
        "copilot:use",
        "dq:read",
    },
    ROLE_COMPLIANCE_REVIEWER: {
        "read:all",
        "cases:read",
        "cases:write",
        "cases:review",
        "models:read",
        "audit:read",
        "copilot:use",
        "dq:read",
    },
    ROLE_AUDITOR: {
        "read:all",
        "cases:read",
        "models:read",
        "audit:read",
        "dq:read",
    },
}

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    tenant_id: str
    email: str
    full_name: str
    role: str
    permissions: frozenset[str]


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> AuthenticatedUser:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = decode_access_token(credentials.credentials)
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user_id = payload.get("sub")
    token_tenant_id = payload.get("tenant_id")
    if not user_id or not token_tenant_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed token claims")

    user = db.query(User).filter(User.user_id == user_id).first()
    if user is None or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User account inactive or missing")

    # Enforce tenant header consistency if client specifies X-Tenant-ID
    header_tenant = request.headers.get("X-Tenant-ID")
    if header_tenant and header_tenant != user.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-tenant access denied",
        )

    perms = frozenset(ROLE_PERMISSIONS.get(user.role, set()))
    return AuthenticatedUser(
        user_id=user.user_id,
        tenant_id=user.tenant_id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        permissions=perms,
    )


def require_permission(required: str):
    """Dependency enforcing that the authenticated user possesses the required permission."""

    def _checker(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if required not in user.permissions:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' lacks required permission '{required}'",
            )
        return user

    return _checker


def require_roles(allowed_roles: Iterable[str]):
    allowed = set(allowed_roles)

    def _checker(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not permitted for this operation",
            )
        return user

    return _checker
