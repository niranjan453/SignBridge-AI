from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool

from app.auth import DB, CurrentUser, OptionalUser
from app.models import Feedback, Translation, User
from app.schemas import FeedbackIn, HistoryOut, Language, Mode, TextInput, TranslationOut

router = APIRouter(tags=["translations"])


def owned_translation(db: DB, user: CurrentUser, translation_id: UUID) -> Translation:
    record = db.scalar(select(Translation).where(Translation.user_id == user.id, Translation.id == translation_id))
    if record is None:
        raise HTTPException(404, "Translation not found")
    return record


@router.get("/history", response_model=list[HistoryOut])
def list_history(db: DB, user: CurrentUser, offset: Annotated[int, Query(ge=0)] = 0,
                 limit: Annotated[int, Query(ge=1, le=100)] = 20):
    return list(db.scalars(select(Translation).where(Translation.user_id == user.id)
                           .order_by(Translation.created_at.desc(), Translation.id.desc()).offset(offset).limit(limit)))


@router.delete("/history", status_code=204)
def clear_history(db: DB, user: CurrentUser):
    db.execute(delete(Translation).where(Translation.user_id == user.id))
    db.commit()
    return Response(status_code=204)


@router.get("/history/{translation_id}", response_model=HistoryOut)
def get_history(translation_id: UUID, db: DB, user: CurrentUser):
    return owned_translation(db, user, translation_id)


@router.delete("/history/{translation_id}", status_code=204)
def delete_history(translation_id: UUID, db: DB, user: CurrentUser):
    db.delete(owned_translation(db, user, translation_id))
    db.commit()
    return Response(status_code=204)


@router.post("/history/{translation_id}/feedback", response_model=FeedbackIn, status_code=201)
def create_feedback(translation_id: UUID, data: FeedbackIn, db: DB, user: CurrentUser):
    owned_translation(db, user, translation_id)
    db.add(Feedback(translation_id=translation_id, **data.model_dump()))
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        owned_translation(db, user, translation_id)
        raise HTTPException(409, "Feedback already exists for this translation") from None
    return data
