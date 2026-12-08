"""Shared pytest fixtures for TRUSTGRAPH AI test suite."""

import os
from pathlib import Path
import tempfile

import pytest
from fastapi.testclient import TestClient

# Configure isolated test environment before importing app/settings
_TEST_DIR = Path(tempfile.mkdtemp(prefix="trustgraph_test_"))
os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DIR / 'test.db'}"
os.environ["ML_ARTIFACTS_DIR"] = str(_TEST_DIR / "artifacts")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{_TEST_DIR / 'mlflow.db'}"
os.environ["LLM_PROVIDER"] = "mock"
os.environ["RATE_LIMIT_REQUESTS_PER_MINUTE"] = "2000"

from backend.core.config import get_settings  # noqa: E402

get_settings.cache_clear()

from backend.api.main import create_app  # noqa: E402
from backend.core.database import SessionLocal, init_db  # noqa: E402
from backend.security.rate_limit import reset_rate_limiter  # noqa: E402
from database.seed.seeder import seed_synthetic_datasets, seed_tenants_and_users  # noqa: E402
from graph.store import get_graph_store  # noqa: E402
from ml.training.registry import register_trained_models  # noqa: E402
from ml.training.trainer import train_all_models  # noqa: E402


@pytest.fixture(scope="session")
def trained_environment():
    init_db()
    reset_rate_limiter(2000)
    db = SessionLocal()
    try:
        tid = seed_tenants_and_users(db)
        seed_synthetic_datasets(db, tenant_id=tid, n_tx=400, n_claims=200, n_loans=200, seed=42)
        get_graph_store().sync_from_db(db, tid)
        results = train_all_models(version="v1.0.0-test", seed=42)
        register_trained_models(db, results)
    finally:
        db.close()
    return results


@pytest.fixture(scope="session")
def client(trained_environment):
    app = create_app()
    with TestClient(app) as c:
        yield c


def auth_headers(client: TestClient, email: str, password: str) -> dict[str, str]:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
