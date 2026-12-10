"""Main FastAPI application entrypoint with middleware, health probes, and Prometheus metrics."""

from contextlib import asynccontextmanager
import time
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from backend.api.routers import router as api_v1_router
from backend.core.config import get_settings
from backend.core.database import SessionLocal, init_db
from backend.core.logging import configure_logging, get_logger, request_id_ctx
from backend.core.metrics import REQUEST_COUNT, REQUEST_LATENCY, init_telemetry
from backend.domain.models import BankTransactionRecord
from backend.security.rate_limit import get_rate_limiter, rate_limit_key_from_request
from database.seed.seeder import seed_synthetic_datasets, seed_tenants_and_users
from graph.store import get_graph_store
from ml.training.registry import sync_registry_from_summary

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.validate_runtime_security()
    configure_logging(settings.log_level)
    init_telemetry(settings.otel_service_name, settings.otel_enabled)
    init_db()

    db = SessionLocal()
    try:
        tenant_id = seed_tenants_and_users(db)
        # Seed initial synthetic datasets and model registry on fresh database so platform is immediately usable
        if db.query(BankTransactionRecord).filter(BankTransactionRecord.tenant_id == tenant_id).count() == 0:
            seed_synthetic_datasets(db, tenant_id=tenant_id)
        sync_registry_from_summary(db)
        get_graph_store().sync_from_db(db, tenant_id)
    finally:
        db.close()

    logger.info("TRUSTGRAPH AI API initialized")
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="TRUSTGRAPH AI — Enterprise Fraud Intelligence & Risk Decision Platform",
        version="1.0.0",
        description="Detect Earlier. Investigate Smarter. Protect Every Transaction.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_and_limits(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req_{uuid4().hex[:12]}"
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        path = request.url.path

        try:
            # Apply rate limit to API routes (skip health/metrics probes)
            if path.startswith(settings.api_v1_prefix):
                get_rate_limiter().check(rate_limit_key_from_request(request))

            response: Response = await call_next(request)
            elapsed = time.perf_counter() - start
            REQUEST_COUNT.labels(method=request.method, path=path, status_code=str(response.status_code)).inc()
            REQUEST_LATENCY.labels(method=request.method, path=path).observe(elapsed)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
            if path.startswith(settings.api_v1_prefix):
                response.headers["Cache-Control"] = "no-store"
            return response
        except Exception as exc:
            if hasattr(exc, "status_code") and hasattr(exc, "detail"):
                return JSONResponse(
                    status_code=exc.status_code,
                    content={"detail": exc.detail, "request_id": req_id},
                    headers={"X-Request-ID": req_id},
                )
            logger.exception(f"Unhandled API error: {exc}")
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": req_id},
                headers={"X-Request-ID": req_id},
            )
        finally:
            request_id_ctx.reset(token)

    app.include_router(api_v1_router, prefix=settings.api_v1_prefix)

    @app.get("/health/live", tags=["Health"])
    def health_live():
        return {"status": "alive", "service": settings.app_name}

    @app.get("/health/ready", tags=["Health"])
    def health_ready():
        from pathlib import Path
        db = SessionLocal()
        try:
            db.execute(text("SELECT 1"))
            art_dir = Path(settings.ml_artifacts_dir)
            art_count = len(list(art_dir.glob("*.joblib"))) if art_dir.exists() else 0
            graph_store = get_graph_store()
            graph_nodes = sum(g.number_of_nodes() for g in graph_store._graphs.values())
            return {
                "status": "ready",
                "database": "ok",
                "model_artifacts": art_count,
                "graph_nodes": graph_nodes,
                "llm_provider": settings.llm_provider,
            }
        finally:
            db.close()

    @app.get("/metrics", tags=["Observability"])
    def prometheus_metrics():
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
