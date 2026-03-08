"""FastAPI application entry point."""

from __future__ import annotations

import logging
import sys
from collections import deque
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.deps import get_graphiti, close_graphiti, get_scheduler
from api.routers import ingest, search, qa, crawl, graph, upload, ontology, quality, advanced

# ── In-memory ring-buffer log handler ──
_LOG_BUFFER: deque[str] = deque(maxlen=500)


class _BufferHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        _LOG_BUFFER.append(self.format(record))


def _setup_logging() -> None:
    fmt = logging.Formatter(
        '%(asctime)s  %(levelname)-5s  %(name)s  %(message)s',
        datefmt='%H:%M:%S',
    )
    buf_handler = _BufferHandler()
    buf_handler.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(buf_handler)

    logging.getLogger('uvicorn.access').setLevel(logging.WARNING)


_setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await get_graphiti()
    scheduler = await get_scheduler()
    scheduler.start()
    yield
    scheduler.stop()
    await close_graphiti()


app = FastAPI(
    title="Multimodal Knowledge Graph API",
    description="Build, query and manage knowledge graphs from multimodal data",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest.router, prefix="/ingest", tags=["Ingestion"])
app.include_router(search.router, prefix="/search", tags=["Search"])
app.include_router(qa.router, prefix="/qa", tags=["QA"])
app.include_router(crawl.router, prefix="/crawl", tags=["Crawl"])
app.include_router(graph.router, prefix="/graph", tags=["Graph"])
app.include_router(upload.router, prefix="/upload", tags=["Upload"])
app.include_router(ontology.router, prefix="/ontology", tags=["Ontology"])
app.include_router(quality.router, prefix="/quality", tags=["Quality"])
app.include_router(advanced.router, prefix="/advanced", tags=["Advanced"])


@app.get("/healthcheck")
async def healthcheck():
    return {"status": "ok"}


@app.get("/logs/tail")
async def logs_tail(n: int = Query(default=200, ge=1, le=500)):
    """Return the last *n* log lines from the in-memory ring buffer."""
    lines = list(_LOG_BUFFER)
    return {"lines": lines[-n:]}
