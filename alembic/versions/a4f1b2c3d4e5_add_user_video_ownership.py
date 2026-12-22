"""add user_videos ownership and analysis_results.user_id

Revision ID: a4f1b2c3d4e5
Revises: 9c70c69300a4
Create Date: 2026-12-18 01:10:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a4f1b2c3d4e5"
down_revision: Union[str, Sequence[str], None] = "9c70c69300a4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "user_videos",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("video_id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id", "video_id", name="uq_user_videos_user_video"),
    )
    op.create_index("ix_user_videos_user_id", "user_videos", ["user_id"], unique=False)
    op.create_index("ix_user_videos_video_id", "user_videos", ["video_id"], unique=False)

    with op.batch_alter_table("analysis_results") as batch_op:
        batch_op.add_column(sa.Column("user_id", sa.Integer(), nullable=True))
        batch_op.create_index("ix_analysis_results_user_id", ["user_id"], unique=False)
        batch_op.create_foreign_key(
            "fk_analysis_results_user_id",
            "users",
            ["user_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    with op.batch_alter_table("analysis_results") as batch_op:
        batch_op.drop_constraint("fk_analysis_results_user_id", type_="foreignkey")
        batch_op.drop_index("ix_analysis_results_user_id")
        batch_op.drop_column("user_id")

    op.drop_index("ix_user_videos_video_id", table_name="user_videos")
    op.drop_index("ix_user_videos_user_id", table_name="user_videos")
    op.drop_table("user_videos")
