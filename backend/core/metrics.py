"""Prometheus metrics and optional OpenTelemetry instrumentation."""

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNT = Counter(
    "trustgraph_http_requests_total",
    "Total HTTP requests handled by TRUSTGRAPH AI",
    ["method", "path", "status_code"],
)

REQUEST_LATENCY = Histogram(
    "trustgraph_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)

RISK_SCORING_COUNT = Counter(
    "trustgraph_risk_scoring_total",
    "Total risk scoring evaluations by domain and risk band",
    ["domain", "risk_band"],
)

RISK_SCORING_LATENCY = Histogram(
    "trustgraph_risk_scoring_duration_seconds",
    "Risk scoring pipeline latency in seconds",
    ["domain"],
)

INGESTION_EVENTS_TOTAL = Counter(
    "trustgraph_ingestion_events_total",
    "Total ingested events by domain and status",
    ["domain", "status"],
)

CASES_CREATED_TOTAL = Counter(
    "trustgraph_cases_created_total",
    "Total investigation cases created by domain and priority",
    ["domain", "priority"],
)

ACTIVE_MODEL_INFO = Gauge(
    "trustgraph_active_model_accuracy",
    "Approved model test accuracy by domain",
    ["domain", "model_version"],
)


def init_telemetry(app_name: str = "trustgraph-api", enabled: bool = False) -> None:
    """Initialize OpenTelemetry tracer provider when enabled."""
    if not enabled:
        return
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider

        resource = Resource.create({"service.name": app_name})
        provider = TracerProvider(resource=resource)
        trace.set_tracer_provider(provider)
    except Exception:
        # Telemetry initialization must never prevent service startup
        pass
