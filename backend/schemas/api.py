"""API request and response DTOs."""

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=200)
    password: str = Field(..., min_length=6, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: dict[str, Any]


class UserCreateRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=200)
    full_name: str = Field(..., min_length=2, max_length=160)
    role: Literal[
        "Administrator",
        "Fraud Analyst",
        "Senior Investigator",
        "Risk Manager",
        "Compliance Reviewer",
        "Auditor",
    ]
    password: str = Field(..., min_length=8, max_length=128)


class UserRoleUpdateRequest(BaseModel):
    role: Literal[
        "Administrator",
        "Fraud Analyst",
        "Senior Investigator",
        "Risk Manager",
        "Compliance Reviewer",
        "Auditor",
    ]
    is_active: bool = True


class RiskAssessmentResponse(BaseModel):
    assessment_id: str
    tenant_id: str
    domain: str
    entity_id: str
    subject_token: str
    risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    model_probability: float = Field(..., ge=0.0, le=1.0)
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    graph_risk_indicators: list[dict[str, Any]]
    matched_rules: list[dict[str, Any]]
    explanation: dict[str, Any]
    model_version: str
    assessment_timestamp: datetime
    recommended_next_step: str
    case_id: str | None = None
    latency_ms: float = 0.0


class CaseNoteRequest(BaseModel):
    content: str = Field(..., min_length=2, max_length=4000)
    note_type: Literal["NOTE", "COPILOT_SUMMARY", "ESCALATION"] = "NOTE"
    evidence_refs: list[str] = Field(default_factory=list)
    requires_approval: bool = False


class CaseReviewRequest(BaseModel):
    disposition: Literal[
        "CONFIRMED_SUSPICIOUS_ACTIVITY",
        "FALSE_POSITIVE_CLEARED",
        "ESCALATE_TO_COMPLIANCE",
        "HOLD_FOR_ENHANCED_DUE_DILIGENCE",
        "CLAIM_REFER_TO_SIU",
        "APPLICATION_MANUAL_VERIFICATION",
    ]
    rationale: str = Field(..., min_length=5, max_length=4000)
    case_status: Literal[
        "IN_REVIEW",
        "ESCALATED",
        "PENDING_APPROVAL",
        "CLOSED_CONFIRMED_RISK",
        "CLOSED_FALSE_POSITIVE",
    ]


class CaseAssignRequest(BaseModel):
    assigned_to_user_id: str


class CopilotChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    case_id: str | None = None
    domain: Literal["banking", "insurance", "lending"] | None = None
    entity_id: str | None = None
    save_to_case: bool = False


class ModelPromotionRequest(BaseModel):
    stage: Literal["STAGING", "APPROVED", "ARCHIVED"]
    reason: str = Field(..., min_length=4, max_length=500)


class SettingsUpdateRequest(BaseModel):
    risk_band_low_max: float = Field(..., ge=10.0, le=60.0)
    risk_band_medium_max: float = Field(..., ge=30.0, le=85.0)
    risk_band_high_max: float = Field(..., ge=50.0, le=98.0)
