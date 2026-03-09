"""Advanced feature API routes: export, reasoning, changelog, expiration, entity ops, scheduler."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from api.deps import (
    get_rdf_exporter,
    get_reasoner,
    get_change_logger,
    get_expiration_manager,
    get_entity_disambiguator,
    get_entity_aligner,
    get_scheduler,
)
from api.models.advanced import (
    AlignRequest,
    ChangeLogQuery,
    DisambiguateRequest,
    ExpirationPolicyRequest,
    ExpirationRunRequest,
    ExportRequest,
    ExportResponse,
    InferenceRequest,
    InferenceResultResponse,
    PathRequest,
    RunTaskRequest,
)

router = APIRouter()


# ---- RDF Export ----

@router.post("/export", response_model=ExportResponse)
async def export_graph(req: ExportRequest):
    exporter = await get_rdf_exporter()
    if req.format == "turtle":
        content = await exporter.export_turtle(group_ids=req.group_ids)
    elif req.format == "json_ld":
        content = await exporter.export_json_ld(group_ids=req.group_ids)
    else:
        content = await exporter.export_rdf_xml(group_ids=req.group_ids)
    return ExportResponse(format=req.format, content=content)


@router.post("/export/download")
async def export_download(req: ExportRequest):
    exporter = await get_rdf_exporter()
    if req.format == "turtle":
        content = await exporter.export_turtle(group_ids=req.group_ids)
        media = "text/turtle"
    elif req.format == "json_ld":
        content = await exporter.export_json_ld(group_ids=req.group_ids)
        media = "application/ld+json"
    else:
        content = await exporter.export_rdf_xml(group_ids=req.group_ids)
        media = "application/rdf+xml"
    return PlainTextResponse(content=content, media_type=media)


# ---- Reasoning ----

@router.post("/reasoning/paths")
async def find_paths(req: PathRequest):
    reasoner = await get_reasoner()
    paths = await reasoner.find_paths(req.source, req.target, max_depth=req.max_depth)
    return {"paths": paths, "count": len(paths)}


@router.post("/reasoning/inference", response_model=list[InferenceResultResponse])
async def run_inference(req: InferenceRequest):
    reasoner = await get_reasoner()
    results = await reasoner.run_inference(rule_names=req.rule_names, dry_run=req.dry_run)
    return [
        InferenceResultResponse(
            rule_name=r.rule_name, count=r.count, inferred_edges=r.inferred_edges,
        )
        for r in results
    ]


@router.get("/reasoning/rules")
async def list_inference_rules():
    reasoner = await get_reasoner()
    return [r.model_dump() for r in reasoner.rules]


@router.post("/reasoning/neighbors")
async def common_neighbors(entity_name: str, limit: int = 20):
    reasoner = await get_reasoner()
    results = await reasoner.find_common_neighbors(entity_name, limit=limit)
    return {"results": results}


# ---- Change Log ----

@router.post("/changelog/query")
async def query_changelog(req: ChangeLogQuery):
    cl = await get_change_logger()
    entries = await cl.get_history(
        item_uuid=req.item_uuid, group_id=req.group_id,
        action=req.action, limit=req.limit, offset=req.offset,
    )
    return {"entries": entries, "count": len(entries)}


@router.get("/changelog/stats")
async def changelog_stats():
    cl = await get_change_logger()
    return await cl.get_stats()


# ---- Expiration ----

@router.post("/expiration/run")
async def run_expiration(req: ExpirationRunRequest):
    mgr = await get_expiration_manager()
    results = await mgr.run_expiration(policy_names=req.policy_names, dry_run=req.dry_run)
    return {
        "results": [r.model_dump() for r in results],
        "dry_run": req.dry_run,
    }


@router.post("/expiration/policies")
async def add_expiration_policy(req: ExpirationPolicyRequest):
    from core.update.expiration import ExpirationPolicy
    mgr = await get_expiration_manager()
    policy = ExpirationPolicy(**req.model_dump())
    mgr.add_policy(policy)
    return {"success": True, "policy": req.name}


@router.get("/expiration/policies")
async def list_expiration_policies():
    mgr = await get_expiration_manager()
    return [p.model_dump() for p in mgr.policies]


# ---- Entity Operations ----

@router.post("/entity/disambiguate")
async def disambiguate_entity(req: DisambiguateRequest):
    disambiguator = await get_entity_disambiguator()
    result = await disambiguator.disambiguate(
        req.mention, req.context, req.candidates,
    )
    return result


@router.post("/entity/align")
async def align_entities(req: AlignRequest):
    aligner = await get_entity_aligner()
    proposals = await aligner.align_across_groups(
        req.group_ids, similarity_threshold=req.similarity_threshold,
        max_candidates=req.max_candidates,
    )

    writeback = None
    if req.writeback:
        writeback = await aligner.apply_alignment_proposals(
            proposals,
            min_confidence=req.writeback_min_confidence,
            require_llm_verified=req.require_llm_verified,
            dry_run=req.writeback_dry_run,
        )

    return {"proposals": proposals, "count": len(proposals), "writeback": writeback}


@router.post("/entity/multilingual-aliases")
async def multilingual_aliases(entity_name: str):
    disambiguator = await get_entity_disambiguator()
    result = await disambiguator.generate_multilingual_aliases(entity_name)
    return result


# ---- Scheduler ----

@router.get("/scheduler/tasks")
async def list_scheduled_tasks():
    scheduler = await get_scheduler()
    return scheduler.list_tasks()


@router.post("/scheduler/run")
async def run_scheduled_task(req: RunTaskRequest):
    scheduler = await get_scheduler()
    result = await scheduler.run_task_now(req.task_name)
    return result
