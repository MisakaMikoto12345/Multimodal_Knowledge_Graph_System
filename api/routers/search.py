"""Search API routes."""

from __future__ import annotations

from fastapi import APIRouter

from api.deps import get_graphiti
from api.models.search import SearchRequest, SearchResponse, SearchResultItem

router = APIRouter()


@router.post("/", response_model=SearchResponse)
async def search_graph(req: SearchRequest):
    graphiti = await get_graphiti()
    results = await graphiti.search(
        req.query,
        group_ids=req.group_ids,
    )

    items = []
    for r in results[: req.limit]:
        items.append(
            SearchResultItem(
                uuid=getattr(r, "uuid", ""),
                fact=getattr(r, "fact", str(r)),
                valid_at=str(getattr(r, "valid_at", "")) or None,
                invalid_at=str(getattr(r, "invalid_at", "")) or None,
            )
        )

    return SearchResponse(results=items, total=len(items))
