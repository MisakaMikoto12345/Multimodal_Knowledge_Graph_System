"""QA (question-answering) API routes."""

from __future__ import annotations

from fastapi import APIRouter

from api.deps import get_qa_pipeline
from api.models.qa import QARequestModel, QAResponseModel, SourceRef
from core.qa.pipeline import QARequest

router = APIRouter()


@router.post("/", response_model=QAResponseModel)
async def ask_question(req: QARequestModel):
    pipeline = await get_qa_pipeline()
    qa_req = QARequest(
        question=req.question,
        group_ids=req.group_ids,
        conversation_history=req.conversation_history,
        mode=req.mode,
    )
    result = await pipeline.answer(qa_req)

    sources = [
        SourceRef(
            type=s.type,
            uuid=s.uuid,
            content=s.content,
            valid_at=str(s.valid_at) if s.valid_at else None,
            invalid_at=str(s.invalid_at) if s.invalid_at else None,
        )
        for s in result.sources
    ]

    return QAResponseModel(
        answer=result.answer,
        confidence=result.confidence,
        sources=sources,
        follow_up_questions=result.follow_up_questions,
        intent=result.intent,
        rewritten_query=result.rewritten_query,
    )
