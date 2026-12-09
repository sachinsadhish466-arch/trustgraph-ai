"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import List

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized, environment-driven configuration for TRUSTGRAPH AI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "TRUSTGRAPH AI"
    app_env: str = "development"
    debug: bool = True
    api_v1_prefix: str = "/api/v1"

    # Security
    jwt_secret_key: str = Field(
        default="dev-only-change-me-in-production-32chars-min",
        min_length=16,
    )
    allow_insecure_demo_secret: bool = False
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    rate_limit_requests_per_minute: int = 240
    max_csv_upload_bytes: int = 10 * 1024 * 1024

    def validate_runtime_security(self) -> None:
        """Fail closed if production environment boots with placeholder JWT secrets unless explicit demo flag is set."""
        insecure_defaults = {
            "dev-only-change-me-in-production-32chars-min",
            "change-me-in-production-32chars-minimum",
        }
        if (
            self.app_env.lower() == "production"
            and self.jwt_secret_key in insecure_defaults
            and not self.allow_insecure_demo_secret
        ):
            raise RuntimeError(
                "Refusing to start in production mode with insecure default JWT_SECRET_KEY. "
                "Set a strong vaulted JWT_SECRET_KEY or ALLOW_INSECURE_DEMO_SECRET=true for sandbox demos."
            )

    # Database
    database_url: str = "sqlite:///./data/trustgraph.db"

    @model_validator(mode="after")
    def _normalize_postgres_driver(self) -> "Settings":
        """Normalize Render/Heroku postgres:// or postgresql:// URLs to psycopg v3 driver."""
        url = self.database_url.strip()
        if url.startswith("postgres://"):
            self.database_url = "postgresql+psycopg://" + url[len("postgres://") :]
        elif url.startswith("postgresql://"):
            self.database_url = "postgresql+psycopg://" + url[len("postgresql://") :]
        return self

    # Redis
    redis_enabled: bool = False
    redis_url: str = "redis://localhost:6379/0"

    # Neo4j
    neo4j_enabled: bool = False
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "trustgraph_neo4j_dev"

    # Streaming
    kafka_enabled: bool = False
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_tx_topic: str = "trustgraph.banking.transactions"
    kafka_risk_topic: str = "trustgraph.risk.assessments"
    kafka_dlq_topic: str = "trustgraph.events.dlq"

    # MLflow & Artifacts
    mlflow_tracking_uri: str = "sqlite:///./data/mlflow.db"
    ml_artifacts_dir: str = "ml/artifacts"

    # Configurable Risk Bands (0-100 scale)
    risk_band_low_max: float = 34.99
    risk_band_medium_max: float = 64.99
    risk_band_high_max: float = 84.99

    # LLM / RAG
    llm_provider: str = "mock"  # mock | gemini | openai
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Observability
    otel_enabled: bool = False
    otel_service_name: str = "trustgraph-api"
    log_level: str = "INFO"

    # Tenant
    default_tenant_id: str = "tenant-india-bank-01"

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def classify_risk_band(self, risk_score: float) -> str:
        """Map a 0-100 risk score to a configurable risk band."""
        if risk_score <= self.risk_band_low_max:
            return "LOW"
        if risk_score <= self.risk_band_medium_max:
            return "MEDIUM"
        if risk_score <= self.risk_band_high_max:
            return "HIGH"
        return "CRITICAL"


@lru_cache
def get_settings() -> Settings:
    return Settings()
