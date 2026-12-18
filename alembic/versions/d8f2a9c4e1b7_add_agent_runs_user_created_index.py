"""add composite index ix_agent_runs_user_created for daily token budget queries

Revision ID: d8f2a9c4e1b7
Revises: c5e1d7a3b9f2
Create Date: 2026-12-13 12:15:00.000000

"""
from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d8f2a9c4e1b7"
down_revision: str | Sequence[str] | None = "c5e1d7a3b9f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create composite index on agent_runs(user_id, created_at) idempotently."""
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_agent_runs_user_created "
        "ON agent_runs (user_id, created_at)"
    )


def downgrade() -> None:
    """Drop composite index on agent_runs(user_id, created_at) safely."""
    op.execute("DROP INDEX IF EXISTS ix_agent_runs_user_created")
