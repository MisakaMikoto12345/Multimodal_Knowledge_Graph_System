"""File upload API routes."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api.deps import get_orchestrator, get_ontology_manager
from core.config import get_settings

router = APIRouter()


class UploadResponse(BaseModel):
    filename: str
    size_bytes: int
    episodes_created: int = 0
    total_chunks: int = 0
    errors: list[str] = Field(default_factory=list)
    processing_logs: list[str] = Field(default_factory=list)
    processed_text_previews: list[dict] = Field(default_factory=list)
    chunk_details: list[dict] = Field(default_factory=list)
    dedup_summary: list[dict] = Field(default_factory=list)
    alignment_proposals: list[dict] = Field(default_factory=list)


@router.post("/", response_model=UploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    group_id: str = Form(default=""),
    source_description: str = Form(default=""),
    extraction_instructions: str = Form(default=""),
    context_text: str = Form(default=""),
    schema_name: str = Form(default=""),
):
    settings = get_settings()
    upload_dir = settings.upload_path
    save_path = upload_dir / file.filename

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    entity_models, edge_models, ontology_instructions = None, None, None
    if schema_name:
        mgr = await get_ontology_manager()
        entity_models, edge_models = mgr.to_graphiti_types(schema_name)
        ontology_instructions = mgr.get_extraction_instructions(schema_name)
        entity_models = entity_models or None
        edge_models = edge_models or None

    final_instructions = extraction_instructions or ""
    if ontology_instructions:
        final_instructions = f"{ontology_instructions}\n{final_instructions}" if final_instructions else ontology_instructions

    size = save_path.stat().st_size
    orchestrator = await get_orchestrator()
    report = await orchestrator.ingest_file(
        file_path=str(save_path),
        group_id=group_id or None,
        source_description=source_description or None,
        extraction_instructions=final_instructions or None,
        context_text=context_text or None,
        entity_types=entity_models,
        edge_types=edge_models,
    )

    return UploadResponse(
        filename=file.filename,
        size_bytes=size,
        episodes_created=report.episodes_created,
        total_chunks=report.total_chunks,
        errors=report.errors,
        processing_logs=report.processing_logs,
        processed_text_previews=report.processed_text_previews,
        chunk_details=report.chunk_details,
        dedup_summary=report.dedup_summary,
        alignment_proposals=report.alignment_proposals,
    )


@router.post("/stream")
async def upload_file_stream(
    file: UploadFile = File(...),
    group_id: str = Form(default=""),
    source_description: str = Form(default=""),
    extraction_instructions: str = Form(default=""),
    context_text: str = Form(default=""),
    schema_name: str = Form(default=""),
):
    """SSE streaming variant of file upload — sends progress events as chunks are processed."""
    settings = get_settings()
    upload_dir = settings.upload_path
    save_path = upload_dir / file.filename

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    entity_models, edge_models, ontology_instructions = None, None, None
    if schema_name:
        mgr = await get_ontology_manager()
        entity_models, edge_models = mgr.to_graphiti_types(schema_name)
        ontology_instructions = mgr.get_extraction_instructions(schema_name)
        entity_models = entity_models or None
        edge_models = edge_models or None

    final_instructions = extraction_instructions or ""
    if ontology_instructions:
        final_instructions = f"{ontology_instructions}\n{final_instructions}" if final_instructions else ontology_instructions

    orchestrator = await get_orchestrator()
    event_stream = orchestrator.ingest_file_stream(
        file_path=str(save_path),
        group_id=group_id or None,
        source_description=source_description or None,
        extraction_instructions=final_instructions or None,
        context_text=context_text or None,
        entity_types=entity_models,
        edge_types=edge_models,
    )
    return StreamingResponse(event_stream, media_type="text/event-stream")
