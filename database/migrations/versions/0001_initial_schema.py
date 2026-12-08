"""Initial TRUSTGRAPH AI schema.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-03
"""

from alembic import op
import sqlalchemy as sa

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    from backend.core.database import Base
    import backend.domain.models  # noqa: F401

    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    from backend.core.database import Base
    import backend.domain.models  # noqa: F401

    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind)
