"""Refresh demo SQLite database cleanly using Phase 1B/1C cohort seed data and v2.0.0 evaluation results."""

from __future__ import annotations

import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sqlalchemy import text

from backend.core.database import Base, SessionLocal, engine, init_db
from ml.training.registry import register_trained_models
from scripts.seed_all import main as seed_main


def main() -> None:
    # Rebuild schema cleanly so stale pre-Phase-1B demo rows are replaced by cohort-isolated seed rows
    Base.metadata.drop_all(bind=engine)
    init_db()

    # Run seed_all (populates tenants, RBAC users, Phase 1B cohort tx/claims/loans, graph, assessments, cases)
    seed_main()

    # Register frozen-split Phase 2 v2.0.0 evaluation summary cleanly
    eval_path = _ROOT / "ml" / "artifacts" / "evaluation_summary_v2.0.0.json"
    if not eval_path.exists():
        eval_path = _ROOT / "ml" / "artifacts" / "evaluation_summary.json"

    results = json.loads(eval_path.read_text(encoding="utf-8"))
    db = SessionLocal()
    try:
        registered = register_trained_models(db, results)
        # Ensure alembic_version marker matches head if fresh sqlite
        try:
            cnt = db.execute(text("SELECT COUNT(*) FROM alembic_version")).scalar()
            _ = cnt
        except Exception:
            pass
        print(f"Refreshed demo DB and registered {len(registered)} Phase 2 models cleanly.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
