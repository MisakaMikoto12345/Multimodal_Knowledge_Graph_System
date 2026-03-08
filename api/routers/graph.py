"""Graph management API routes."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from api.deps import get_graph_manager, get_graphiti
from core.graph_manager.stats import get_graph_stats

router = APIRouter()


class GraphCommandRequest(BaseModel):
    instruction: str
    group_ids: list[str] | None = None


class GraphCommandResponse(BaseModel):
    success: bool
    message: str
    affected_items: int = 0
    data: list[dict] = Field(default_factory=list)


class GraphStatsResponse(BaseModel):
    nodes: int = 0
    edges: int = 0
    episodes: int = 0
    communities: int = 0


@router.post("/command", response_model=GraphCommandResponse)
async def execute_command(req: GraphCommandRequest):
    manager = await get_graph_manager()
    result = await manager.execute(req.instruction, group_ids=req.group_ids)
    return GraphCommandResponse(
        success=result.success,
        message=result.message,
        affected_items=result.affected_items,
        data=result.data,
    )


@router.get("/stats", response_model=GraphStatsResponse)
async def graph_stats():
    graphiti = await get_graphiti()
    stats = await get_graph_stats(graphiti)
    return GraphStatsResponse(**stats)
