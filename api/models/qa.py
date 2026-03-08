"""Request/response models for QA endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QARequestModel(BaseModel):
    question: str
    group_ids: list[str] | None = None
    conversation_history: list[dict] | None = None
    mode: str = "auto"


class SourceRef(BaseModel):
    type: str
    uuid: str
    content: str
    valid_at: str | None = None
    invalid_at: str | None = None


class QAResponseModel(BaseModel):
    answer: str
    confidence: float
    sources: list[SourceRef] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    intent: str = ""
    rewritten_query: str = ""
