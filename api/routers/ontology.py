"""Ontology / Schema management API routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.deps import get_ontology_manager
from api.models.ontology import (
    AddEdgeTypeRequest,
    AddEntityTypeRequest,
    AddSynonymRequest,
    CreateSchemaRequest,
    SchemaResponse,
)

router = APIRouter()


@router.get("/schemas", response_model=list[str])
async def list_schemas():
    mgr = await get_ontology_manager()
    return mgr.list_schemas()


@router.post("/schemas", response_model=SchemaResponse)
async def create_schema(req: CreateSchemaRequest):
    mgr = await get_ontology_manager()
    schema = mgr.create_schema(req.name, req.description, req.version)
    return SchemaResponse(**schema.model_dump())


@router.get("/schemas/{name}", response_model=SchemaResponse)
async def get_schema(name: str):
    mgr = await get_ontology_manager()
    schema = mgr.get_schema(name)
    if schema is None:
        raise HTTPException(status_code=404, detail=f"Schema '{name}' not found")
    return SchemaResponse(**schema.model_dump())


@router.delete("/schemas/{name}")
async def delete_schema(name: str):
    mgr = await get_ontology_manager()
    ok = mgr.delete_schema(name)
    return {"success": ok}


@router.post("/entity-types")
async def add_entity_type(req: AddEntityTypeRequest):
    mgr = await get_ontology_manager()
    edef = mgr.add_entity_type(
        req.schema_name, req.name,
        display_name=req.display_name,
        description=req.description,
        parent_type=req.parent_type,
        properties=req.properties,
        aliases=req.aliases,
    )
    return edef.model_dump()


@router.delete("/entity-types/{schema_name}/{type_name}")
async def remove_entity_type(schema_name: str, type_name: str):
    mgr = await get_ontology_manager()
    ok = mgr.remove_entity_type(schema_name, type_name)
    return {"success": ok}


@router.post("/edge-types")
async def add_edge_type(req: AddEdgeTypeRequest):
    mgr = await get_ontology_manager()
    edef = mgr.add_edge_type(
        req.schema_name, req.name,
        display_name=req.display_name,
        description=req.description,
        source_entity_types=req.source_entity_types,
        target_entity_types=req.target_entity_types,
        properties=req.properties,
        aliases=req.aliases,
        cardinality=req.cardinality,
    )
    return edef.model_dump()


@router.delete("/edge-types/{schema_name}/{type_name}")
async def remove_edge_type(schema_name: str, type_name: str):
    mgr = await get_ontology_manager()
    ok = mgr.remove_edge_type(schema_name, type_name)
    return {"success": ok}


@router.post("/synonyms")
async def add_synonym(req: AddSynonymRequest):
    mgr = await get_ontology_manager()
    mgr.add_synonym(req.schema_name, req.alias, req.canonical)
    return {"success": True}


@router.delete("/synonyms/{schema_name}/{alias}")
async def remove_synonym(schema_name: str, alias: str):
    mgr = await get_ontology_manager()
    ok = mgr.remove_synonym(schema_name, alias)
    return {"success": ok}


@router.post("/schemas/{name}/sync")
async def sync_to_neo4j(name: str):
    mgr = await get_ontology_manager()
    await mgr.sync_to_neo4j(name)
    return {"success": True, "message": f"Schema '{name}' synced to Neo4j"}
