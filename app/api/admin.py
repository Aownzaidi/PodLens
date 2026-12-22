"""Role-based administration endpoints (requires is_admin=True)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.auth import require_admin_user
from app.api.schemas import (
    AdminOverviewOut,
    AdminUserOut,
    AdminUserRoleUpdateRequest,
)
from app.database.connection import get_db
from app.models.database_models import AnalysisResult, User, UserVideo, Video

router = APIRouter(tags=["Admin"])


@router.get("/overview", response_model=AdminOverviewOut)
def get_admin_overview(
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin_user),
):
    total_users = db.execute(select(func.count(User.id))).scalar_one()
    admin_count = db.execute(
        select(func.count(User.id)).where(User.is_admin.is_(True))
    ).scalar_one()
    approved_users = db.execute(
        select(func.count(User.id)).where(User.is_approved.is_(True))
    ).scalar_one()
    total_videos = db.execute(select(func.count(Video.id))).scalar_one()
    total_analyses = db.execute(select(func.count(AnalysisResult.id))).scalar_one()
    return AdminOverviewOut(
        total_users=int(total_users or 0),
        admin_count=int(admin_count or 0),
        approved_users=int(approved_users or 0),
        total_videos=int(total_videos or 0),
        total_analyses=int(total_analyses or 0),
    )


@router.get("/users", response_model=list[AdminUserOut])
def list_users(
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin_user),
):
    users = db.execute(select(User).order_by(User.id.asc())).scalars().all()
    counts = dict(
        db.execute(
            select(UserVideo.user_id, func.count(UserVideo.id)).group_by(UserVideo.user_id)
        ).all()
    )
    return [
        AdminUserOut(
            id=u.id,
            email=u.email,
            name=u.name,
            role="admin" if u.is_admin else "user",
            is_approved=bool(u.is_approved),
            is_admin=bool(u.is_admin),
            analyzed_videos_count=int(counts.get(u.id, 0) or 0),
            created_at=u.created_at,
            last_login_at=u.last_login_at,
        )
        for u in users
    ]


@router.patch("/users/{user_id}/role", response_model=AdminUserOut)
def update_user_role(
    user_id: int,
    payload: AdminUserRoleUpdateRequest,
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin_user),
):
    target = db.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail=f"User '{user_id}' not found.")

    if target.id == admin.id and payload.role != "admin":
        raise HTTPException(
            status_code=400,
            detail="Administrators cannot revoke their own admin role.",
        )

    target.is_admin = payload.role == "admin"
    if payload.is_approved is not None:
        if target.id == admin.id and not payload.is_approved:
            raise HTTPException(
                status_code=400,
                detail="Administrators cannot unapprove their own account.",
            )
        target.is_approved = bool(payload.is_approved)

    db.commit()
    db.refresh(target)

    video_count = db.execute(
        select(func.count(UserVideo.id)).where(UserVideo.user_id == target.id)
    ).scalar_one()
    return AdminUserOut(
        id=target.id,
        email=target.email,
        name=target.name,
        role="admin" if target.is_admin else "user",
        is_approved=bool(target.is_approved),
        is_admin=bool(target.is_admin),
        analyzed_videos_count=int(video_count or 0),
        created_at=target.created_at,
        last_login_at=target.last_login_at,
    )
