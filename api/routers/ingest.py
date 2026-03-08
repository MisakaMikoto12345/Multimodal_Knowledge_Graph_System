"""Ingestion API routes."""

from __future__ import annotations

import logging

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from api.deps import get_orchestrator, get_ontology_manager
from api.models.ingest import TextIngestRequest, IngestResponse

logger = logging.getLogger(__name__)

router = APIRouter()


async def _resolve_ontology(schema_name: str | None):
    """Load ontology schema and return (entity_models, edge_models, extra_instructions)."""
    if not schema_name:
        return None, None, None
    mgr = await get_ontology_manager()
    entity_models, edge_models = mgr.to_graphiti_types(schema_name)
    extra_instructions = mgr.get_extraction_instructions(schema_name)
    logger.info(
        "Ontology '%s' loaded: %d entity types, %d edge types",
        schema_name, len(entity_models), len(edge_models),
    )
    return entity_models or None, edge_models or None, extra_instructions


@router.post("/text/stream")
async def ingest_text_stream(req: TextIngestRequest):
    """SSE streaming variant of text ingestion."""
    orchestrator = await get_orchestrator()

    entity_models, edge_models, ontology_instructions = await _resolve_ontology(req.schema_name)

    instructions = req.extraction_instructions or ""
    if ontology_instructions:
        instructions = f"{ontology_instructions}\n{instructions}" if instructions else ontology_instructions

    event_stream = orchestrator.ingest_text_stream(
        text=req.text,
        name=req.name,
        group_id=req.group_id,
        source_description=req.source_description,
        extraction_instructions=instructions or None,
        entity_types=entity_models,
        edge_types=edge_models,
    )
    return StreamingResponse(event_stream, media_type="text/event-stream")


@router.post("/text", response_model=IngestResponse)
async def ingest_text(req: TextIngestRequest):
    orchestrator = await get_orchestrator()

    entity_models, edge_models, ontology_instructions = await _resolve_ontology(req.schema_name)

    instructions = req.extraction_instructions or ""
    if ontology_instructions:
        instructions = f"{ontology_instructions}\n{instructions}" if instructions else ontology_instructions

    report = await orchestrator.ingest_text(
        text=req.text,
        name=req.name,
        group_id=req.group_id,
        source_description=req.source_description,
        extraction_instructions=instructions or None,
        entity_types=entity_models,
        edge_types=edge_models,
    )
    return IngestResponse(
        episodes_created=report.episodes_created,
        total_chunks=report.total_chunks,
        source_files=report.source_files,
        errors=report.errors,
        processing_logs=report.processing_logs,
        processed_text_previews=report.processed_text_previews,
        chunk_details=report.chunk_details,
        dedup_summary=report.dedup_summary,
        alignment_proposals=report.alignment_proposals,
    )


@router.post("/file", response_model=IngestResponse)
async def ingest_file(
    file_path: str,
    group_id: str | None = None,
    source_description: str | None = None,
    schema_name: str | None = None,
):
    orchestrator = await get_orchestrator()

    entity_models, edge_models, ontology_instructions = await _resolve_ontology(schema_name)

    report = await orchestrator.ingest_file(
        file_path=file_path,
        group_id=group_id,
        source_description=source_description,
        extraction_instructions=ontology_instructions,
        entity_types=entity_models,
        edge_types=edge_models,
    )
    return IngestResponse(
        episodes_created=report.episodes_created,
        total_chunks=report.total_chunks,
        source_files=report.source_files,
        errors=report.errors,
        processing_logs=report.processing_logs,
        processed_text_previews=report.processed_text_previews,
        chunk_details=report.chunk_details,
        dedup_summary=report.dedup_summary,
        alignment_proposals=report.alignment_proposals,
    )
