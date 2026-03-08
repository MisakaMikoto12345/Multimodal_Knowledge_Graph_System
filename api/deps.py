"""FastAPI dependency injection — shared Graphiti instance and helpers."""

from __future__ import annotations

from graphiti_core import Graphiti

from core.config import get_settings
from core.client_factory import create_graphiti, create_llm_client, create_embedder
from core.multimodal.router import MediaRouter
from core.multimodal.text_handler import TextHandler, PDFHandler, DocxHandler
from core.multimodal.image_handler import ImageHandler
from core.multimodal.audio_handler import AudioHandler
from core.multimodal.video_handler import VideoHandler
from core.ingestion.orchestrator import IngestionOrchestrator
from core.qa.pipeline import QAPipeline
from core.crawler.engine import CrawlEngine
from core.graph_manager.nl_manager import NLGraphManager
from core.schema.ontology_manager import OntologyManager
from core.quality.checker import QualityChecker
from core.storage.rdf_exporter import RDFExporter
from core.storage.reasoner import GraphReasoner
from core.update.changelog import ChangeLogger
from core.update.expiration import ExpirationManager
from core.update.scheduler import TaskScheduler
from core.entity.disambiguator import EntityDisambiguator, EntityAligner

_graphiti: Graphiti | None = None
_router: MediaRouter | None = None
_ontology_mgr: OntologyManager | None = None
_scheduler: TaskScheduler | None = None


async def get_graphiti() -> Graphiti:
    global _graphiti
    if _graphiti is None:
        _graphiti = await create_graphiti()
    return _graphiti


async def close_graphiti():
    global _graphiti
    if _graphiti is not None:
        await _graphiti.close()
        _graphiti = None


def get_media_router() -> MediaRouter:
    global _router
    if _router is None:
        _router = MediaRouter()
        _router.register(TextHandler())
        _router.register(PDFHandler())
        _router.register(DocxHandler())
        _router.register(ImageHandler())
        _router.register(AudioHandler())
        _router.register(VideoHandler())
    return _router


async def get_orchestrator() -> IngestionOrchestrator:
    g = await get_graphiti()
    r = get_media_router()
    return IngestionOrchestrator(g, r)


async def get_qa_pipeline() -> QAPipeline:
    g = await get_graphiti()
    return QAPipeline(g)


async def get_crawl_engine() -> CrawlEngine:
    g = await get_graphiti()
    r = get_media_router()
    s = get_settings()
    return CrawlEngine(g, r, tavily_api_key=s.tavily_api_key)


async def get_graph_manager() -> NLGraphManager:
    g = await get_graphiti()
    return NLGraphManager(g)


async def get_ontology_manager() -> OntologyManager:
    global _ontology_mgr
    if _ontology_mgr is None:
        g = await get_graphiti()
        _ontology_mgr = OntologyManager(graphiti=g)
    return _ontology_mgr


async def get_quality_checker() -> QualityChecker:
    g = await get_graphiti()
    return QualityChecker(g)


async def get_rdf_exporter() -> RDFExporter:
    g = await get_graphiti()
    return RDFExporter(g)


async def get_reasoner() -> GraphReasoner:
    g = await get_graphiti()
    return GraphReasoner(g)


async def get_change_logger() -> ChangeLogger:
    g = await get_graphiti()
    return ChangeLogger(g)


async def get_expiration_manager() -> ExpirationManager:
    g = await get_graphiti()
    return ExpirationManager(g)


async def get_entity_disambiguator() -> EntityDisambiguator:
    return EntityDisambiguator()


async def get_entity_aligner() -> EntityAligner:
    g = await get_graphiti()
    return EntityAligner(g)


async def get_scheduler() -> TaskScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = TaskScheduler()

        g = await get_graphiti()
        exp_mgr = ExpirationManager(g)
        checker = QualityChecker(g)

        async def expiration_task():
            await exp_mgr.run_expiration(dry_run=False)

        async def quality_task():
            await checker.run_full_check()

        _scheduler.register(
            "auto_expiration", expiration_task,
            interval_seconds=86400, description="每日自动过期检查",
        )
        _scheduler.register(
            "quality_check", quality_task,
            interval_seconds=43200, description="每12小时质量检查",
        )
    return _scheduler
