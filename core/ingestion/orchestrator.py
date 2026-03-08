"""IngestionOrchestrator — the main entry point for ingesting data into the KG.

Flow:
  1. Parse user instruction (optional — can also accept raw params)
  2. Route file through multimodal pipeline to get text
  3. Chunk text
  4. Call ``graphiti.add_episode`` for each chunk
  5. Return summary report
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType

from ..entity.normalizer import EntityNormalizationPipeline
from ..multimodal.base import ProcessedContent
from ..multimodal.chunker import chunk_text
from ..multimodal.router import MediaRouter

logger = logging.getLogger(__name__)

_DEFAULT_NORMALIZATION_INSTRUCTIONS = (
    "When extracting entity names, apply the following normalization rules:\n"
    "- Use the most complete and canonical form of each entity name.\n"
    "- Remove administrative suffixes from location names "
    "(e.g., '北京市' → '北京', 'New York City' → 'New York').\n"
    "- Use full official names for organizations "
    "(e.g., 'MIT' → 'Massachusetts Institute of Technology').\n"
    "- For well-known entities, prefer the most widely recognized name "
    "across languages.\n"
    "- Normalize date formats to ISO 8601 (YYYY-MM-DD) in attributes.\n"
)


class IngestionReport(BaseModel):
    """Summary returned after an ingestion run."""

    episodes_created: int = 0
    total_chunks: int = 0
    source_files: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    processing_logs: list[str] = Field(default_factory=list)
    processed_text_previews: list[dict] = Field(default_factory=list)
    chunk_details: list[dict] = Field(default_factory=list)
    alignment_proposals: list[dict[str, Any]] = Field(default_factory=list)
    dedup_summary: list[dict[str, Any]] = Field(default_factory=list)
    """Per-entity dedup records aggregated from all chunks.
    Each entry: {extracted_name, resolved_name, method, confidence, is_duplicate, chunk_index}
    """


class IngestionOrchestrator:
    """Coordinates multimodal processing → Graphiti ingestion."""

    def __init__(
        self,
        graphiti: Graphiti,
        router: MediaRouter,
        normalizer: EntityNormalizationPipeline | None = None,
    ):
        self.graphiti = graphiti
        self.router = router
        self.normalizer = normalizer or EntityNormalizationPipeline()

    @staticmethod
    def _collect_dedup_from_result(result: Any, chunk_index: int) -> list[dict[str, Any]]:
        """Extract dedup_details from an AddEpisodeResults into serialisable dicts."""
        details = getattr(result, 'dedup_details', None)
        if not details:
            return []
        return [
            {
                'extracted_name': d.extracted_name,
                'resolved_name': d.resolved_name,
                'method': d.method,
                'confidence': round(d.confidence, 4),
                'is_duplicate': d.is_duplicate,
                'chunk_index': chunk_index,
            }
            for d in details
        ]

    def _build_extraction_instructions(self, user_instructions: str | None) -> str:
        """Merge default normalization instructions with user-provided ones."""
        parts = [_DEFAULT_NORMALIZATION_INSTRUCTIONS]
        if user_instructions:
            parts.append(user_instructions)
        return "\n".join(parts)

    async def ingest_file(
        self,
        file_path: str,
        *,
        group_id: str | None = None,
        source_description: str | None = None,
        extraction_instructions: str | None = None,
        context_text: str | None = None,
        entity_types: list | None = None,
        edge_types: list | None = None,
        reference_time: datetime | None = None,
        auto_align: bool = False,
    ) -> IngestionReport:
        """Process a single file and ingest into the knowledge graph."""
        report = IngestionReport()
        path = Path(file_path)
        report.source_files.append(path.name)

        report.processing_logs.append(f'开始处理文件: {path.name}')
        if context_text:
            report.processing_logs.append(f'附带补充上下文: {len(context_text)} 字符')
        try:
            contents = await self.router.process(file_path, context_text=context_text or "")
        except Exception as e:
            report.errors.append(f"Processing {path.name} failed: {e}")
            report.processing_logs.append(f'文件处理失败: {e}')
            return report
        report.processing_logs.append(f'文件解析完成: 生成 {len(contents)} 个内容片段')

        if context_text:
            for content in contents:
                content.text = f"[补充上下文]\n{context_text}\n\n[原始内容]\n{content.text}"
            report.processing_logs.append('已将补充上下文拼接到文件内容前')

        ref_time = reference_time or datetime.now(timezone.utc)

        for content_idx, content in enumerate(contents):
            report.processed_text_previews.append(
                {
                    'source_name': content.source_name,
                    'source_type': content.source_type,
                    'metadata': content.metadata,
                    'text_preview': content.text[:500],
                    'text_length': len(content.text),
                }
            )
            report.processing_logs.append(
                f'内容片段 {content_idx + 1}/{len(contents)}: {content.source_type}, 文本长度 {len(content.text)}'
            )
            chunks = content.chunks or chunk_text(content.text)
            report.total_chunks += len(chunks)
            report.processing_logs.append(
                f'内容片段 {content_idx + 1}: 切分为 {len(chunks)} 个文本块'
            )

            for i, chunk in enumerate(chunks):
                detail: dict = {
                    'source_name': content.source_name,
                    'source_type': content.source_type,
                    'chunk_index': i,
                    'chunk_preview': chunk[:300],
                    'chunk_length': len(chunk),
                    'status': 'pending',
                }
                try:
                    episode_name = f"{path.stem}-chunk-{i}"
                    merged_instructions = self._build_extraction_instructions(
                        extraction_instructions,
                    )
                    kwargs: dict = {
                        "name": episode_name,
                        "episode_body": chunk,
                        "source": EpisodeType.text,
                        "source_description": source_description or f"Ingested from {path.name}",
                        "reference_time": ref_time,
                        "custom_extraction_instructions": merged_instructions,
                    }
                    if group_id:
                        kwargs["group_id"] = group_id
                    if entity_types:
                        kwargs["entity_types"] = entity_types
                    if edge_types:
                        kwargs["edge_types"] = edge_types

                    result = await self.graphiti.add_episode(**kwargs)
                    report.episodes_created += 1
                    detail.update(
                        {
                            'episode_name': episode_name,
                            'status': 'success',
                            'extracted_nodes': [getattr(n, 'name', '') for n in result.nodes[:20]],
                            'extracted_edges': [getattr(e, 'fact', '') for e in result.edges[:20]],
                            'nodes_count': len(result.nodes),
                            'edges_count': len(result.edges),
                        }
                    )
                    chunk_dedup = self._collect_dedup_from_result(result, i)
                    report.dedup_summary.extend(chunk_dedup)
                    dup_count = sum(1 for d in chunk_dedup if d['is_duplicate'])
                    report.processing_logs.append(
                        f'文本块 {i + 1}/{len(chunks)} 入图成功: '
                        f'节点 {len(result.nodes)} 个, 关系 {len(result.edges)} 条'
                        f' | 消歧: {len(chunk_dedup)} 个实体, {dup_count} 个合并'
                    )

                except Exception as e:
                    msg = f"Chunk {i} of {path.name} failed: {e}"
                    logger.error(msg)
                    report.errors.append(msg)
                    detail.update({'status': 'failed', 'error': str(e)})
                    report.processing_logs.append(f'文本块 {i + 1}/{len(chunks)} 入图失败: {e}')
                finally:
                    report.chunk_details.append(detail)

        if auto_align and group_id and report.episodes_created > 0:
            report = await self._run_post_ingestion_alignment(report, group_id)

        return report

    async def _run_post_ingestion_alignment(
        self, report: IngestionReport, current_group_id: str
    ) -> IngestionReport:
        """Run cross-group entity alignment after ingestion completes."""
        from ..entity.disambiguator import EntityAligner

        try:
            aligner = EntityAligner(self.graphiti)
            from graphiti_core.nodes import EntityNode

            all_group_ids: set[str] = set()
            try:
                nodes = await EntityNode.get_by_group_ids(
                    self.graphiti.driver, [current_group_id], limit=5
                )
                for n in nodes:
                    all_group_ids.add(n.group_id)
            except Exception:
                pass
            all_group_ids.add(current_group_id)

            if len(all_group_ids) >= 2:
                report.processing_logs.append(
                    f'开始跨组对齐: {len(all_group_ids)} 个组'
                )
                proposals = await aligner.align_across_groups(
                    list(all_group_ids),
                    similarity_threshold=0.90,
                )
                report.alignment_proposals = [
                    {k: v for k, v in p.items()} for p in proposals
                ]
                report.processing_logs.append(
                    f'跨组对齐完成: 发现 {len(proposals)} 组候选对齐'
                )
            else:
                report.processing_logs.append('仅有一个组, 跳过跨组对齐')
        except Exception as e:
            logger.warning('Post-ingestion alignment failed: %s', e)
            report.processing_logs.append(f'跨组对齐失败: {e}')

        return report

    async def ingest_text(
        self,
        text: str,
        *,
        name: str = "text-input",
        group_id: str | None = None,
        source_description: str | None = None,
        extraction_instructions: str | None = None,
        entity_types: list | None = None,
        edge_types: list | None = None,
        reference_time: datetime | None = None,
    ) -> IngestionReport:
        """Ingest a raw text string (already processed, no file routing)."""
        report = IngestionReport()
        ref_time = reference_time or datetime.now(timezone.utc)
        report.processing_logs.append(f'开始处理文本输入: {name}')
        chunks = chunk_text(text)
        report.total_chunks = len(chunks)
        report.source_files.append(name)
        report.processed_text_previews.append(
            {
                'source_name': name,
                'source_type': 'text',
                'metadata': {},
                'text_preview': text[:500],
                'text_length': len(text),
            }
        )
        report.processing_logs.append(f'文本切分完成: 共 {len(chunks)} 个文本块')

        for i, chunk in enumerate(chunks):
            detail: dict = {
                'source_name': name,
                'source_type': 'text',
                'chunk_index': i,
                'chunk_preview': chunk[:300],
                'chunk_length': len(chunk),
                'status': 'pending',
            }
            try:
                episode_name = f"{name}-chunk-{i}"
                merged_instructions = self._build_extraction_instructions(
                    extraction_instructions,
                )
                kwargs: dict = {
                    "name": episode_name,
                    "episode_body": chunk,
                    "source": EpisodeType.text,
                    "source_description": source_description or "Direct text input",
                    "reference_time": ref_time,
                    "custom_extraction_instructions": merged_instructions,
                }
                if group_id:
                    kwargs["group_id"] = group_id
                if entity_types:
                    kwargs["entity_types"] = entity_types
                if edge_types:
                    kwargs["edge_types"] = edge_types

                result = await self.graphiti.add_episode(**kwargs)
                report.episodes_created += 1
                detail.update(
                    {
                        'episode_name': episode_name,
                        'status': 'success',
                        'extracted_nodes': [getattr(n, 'name', '') for n in result.nodes[:20]],
                        'extracted_edges': [getattr(e, 'fact', '') for e in result.edges[:20]],
                        'nodes_count': len(result.nodes),
                        'edges_count': len(result.edges),
                    }
                )
                chunk_dedup = self._collect_dedup_from_result(result, i)
                report.dedup_summary.extend(chunk_dedup)
                dup_count = sum(1 for d in chunk_dedup if d['is_duplicate'])
                report.processing_logs.append(
                    f'文本块 {i + 1}/{len(chunks)} 入图成功: '
                    f'节点 {len(result.nodes)} 个, 关系 {len(result.edges)} 条'
                    f' | 消歧: {len(chunk_dedup)} 个实体, {dup_count} 个合并'
                )

            except Exception as e:
                msg = f"Text chunk {i} failed: {e}"
                logger.error(msg)
                report.errors.append(msg)
                detail.update({'status': 'failed', 'error': str(e)})
                report.processing_logs.append(f'文本块 {i + 1}/{len(chunks)} 入图失败: {e}')
            finally:
                report.chunk_details.append(detail)

        return report

    def _sse_event(self, data: dict[str, Any]) -> str:
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    async def ingest_file_stream(
        self,
        file_path: str,
        *,
        group_id: str | None = None,
        source_description: str | None = None,
        extraction_instructions: str | None = None,
        context_text: str | None = None,
        entity_types: list | None = None,
        edge_types: list | None = None,
        reference_time: datetime | None = None,
        auto_align: bool = False,
    ) -> AsyncGenerator[str, None]:
        """Stream SSE events while ingesting a file."""
        report = IngestionReport()
        path = Path(file_path)
        report.source_files.append(path.name)

        yield self._sse_event({'type': 'log', 'message': f'开始处理文件: {path.name}', 'progress': 0.0})
        report.processing_logs.append(f'开始处理文件: {path.name}')

        if context_text:
            yield self._sse_event({'type': 'log', 'message': f'附带补充上下文: {len(context_text)} 字符'})
            report.processing_logs.append(f'附带补充上下文: {len(context_text)} 字符')

        try:
            contents = await self.router.process(file_path, context_text=context_text or "")
        except Exception as e:
            report.errors.append(f"Processing {path.name} failed: {e}")
            yield self._sse_event({'type': 'error', 'message': f'文件处理失败: {e}'})
            yield self._sse_event({'type': 'complete', 'result': report.model_dump()})
            return

        msg = f'文件解析完成: 生成 {len(contents)} 个内容片段'
        report.processing_logs.append(msg)
        yield self._sse_event({'type': 'log', 'message': msg, 'progress': 0.05})

        if context_text:
            for content in contents:
                content.text = f"[补充上下文]\n{context_text}\n\n[原始内容]\n{content.text}"

        ref_time = reference_time or datetime.now(timezone.utc)

        all_chunks: list[tuple[ProcessedContent, str]] = []
        for content in contents:
            chunks = content.chunks or chunk_text(content.text)
            for c in chunks:
                all_chunks.append((content, c))
        report.total_chunks = len(all_chunks)

        for content in contents:
            report.processed_text_previews.append({
                'source_name': content.source_name,
                'source_type': content.source_type,
                'metadata': content.metadata,
                'text_preview': content.text[:500],
                'text_length': len(content.text),
            })

        yield self._sse_event({
            'type': 'log',
            'message': f'共 {len(all_chunks)} 个文本块待处理',
            'total_chunks': len(all_chunks),
            'progress': 0.1,
        })

        for i, (content, chunk) in enumerate(all_chunks):
            detail: dict = {
                'source_name': content.source_name,
                'source_type': content.source_type,
                'chunk_index': i,
                'chunk_preview': chunk[:300],
                'chunk_length': len(chunk),
                'status': 'pending',
            }
            progress = 0.1 + 0.85 * (i / max(len(all_chunks), 1))
            yield self._sse_event({
                'type': 'chunk_start',
                'chunk_index': i,
                'total_chunks': len(all_chunks),
                'message': f'正在处理文本块 {i + 1}/{len(all_chunks)}...',
                'progress': round(progress, 3),
            })
            try:
                episode_name = f"{path.stem}-chunk-{i}"
                merged_instructions = self._build_extraction_instructions(extraction_instructions)
                kwargs: dict = {
                    "name": episode_name,
                    "episode_body": chunk,
                    "source": EpisodeType.text,
                    "source_description": source_description or f"Ingested from {path.name}",
                    "reference_time": ref_time,
                    "custom_extraction_instructions": merged_instructions,
                }
                if group_id:
                    kwargs["group_id"] = group_id
                if entity_types:
                    kwargs["entity_types"] = entity_types
                if edge_types:
                    kwargs["edge_types"] = edge_types

                result = await self.graphiti.add_episode(**kwargs)
                report.episodes_created += 1
                detail.update({
                    'episode_name': episode_name,
                    'status': 'success',
                    'extracted_nodes': [getattr(n, 'name', '') for n in result.nodes[:20]],
                    'extracted_edges': [getattr(e, 'fact', '') for e in result.edges[:20]],
                    'nodes_count': len(result.nodes),
                    'edges_count': len(result.edges),
                })
                chunk_dedup = self._collect_dedup_from_result(result, i)
                report.dedup_summary.extend(chunk_dedup)
                dup_count = sum(1 for d in chunk_dedup if d['is_duplicate'])
                log_msg = (
                    f'文本块 {i + 1}/{len(all_chunks)} 入图成功: '
                    f'节点 {len(result.nodes)} 个, 关系 {len(result.edges)} 条'
                    f' | 消歧: {len(chunk_dedup)} 个实体, {dup_count} 个合并'
                )
                report.processing_logs.append(log_msg)
                progress_done = 0.1 + 0.85 * ((i + 1) / max(len(all_chunks), 1))
                yield self._sse_event({
                    'type': 'chunk_done',
                    'chunk_index': i,
                    'total_chunks': len(all_chunks),
                    'episodes_created': report.episodes_created,
                    'message': log_msg,
                    'progress': round(progress_done, 3),
                    'nodes_count': len(result.nodes),
                    'edges_count': len(result.edges),
                })
            except Exception as e:
                msg = f"Chunk {i} of {path.name} failed: {e}"
                logger.error(msg)
                report.errors.append(msg)
                detail.update({'status': 'failed', 'error': str(e)})
                report.processing_logs.append(f'文本块 {i + 1}/{len(all_chunks)} 入图失败: {e}')
                yield self._sse_event({
                    'type': 'chunk_error',
                    'chunk_index': i,
                    'message': f'文本块 {i + 1} 失败: {e}',
                    'progress': round(0.1 + 0.85 * ((i + 1) / max(len(all_chunks), 1)), 3),
                })
            finally:
                report.chunk_details.append(detail)

        if auto_align and group_id and report.episodes_created > 0:
            yield self._sse_event({'type': 'log', 'message': '正在进行跨组实体对齐...', 'progress': 0.96})
            report = await self._run_post_ingestion_alignment(report, group_id)

        yield self._sse_event({'type': 'log', 'message': '构建完成', 'progress': 1.0})
        yield self._sse_event({'type': 'complete', 'result': report.model_dump()})

    async def ingest_text_stream(
        self,
        text: str,
        *,
        name: str = "text-input",
        group_id: str | None = None,
        source_description: str | None = None,
        extraction_instructions: str | None = None,
        entity_types: list | None = None,
        edge_types: list | None = None,
        reference_time: datetime | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream SSE events while ingesting text."""
        report = IngestionReport()
        ref_time = reference_time or datetime.now(timezone.utc)
        report.source_files.append(name)

        yield self._sse_event({'type': 'log', 'message': f'开始处理文本输入: {name}', 'progress': 0.0})
        report.processing_logs.append(f'开始处理文本输入: {name}')

        chunks = chunk_text(text)
        report.total_chunks = len(chunks)
        report.processed_text_previews.append({
            'source_name': name,
            'source_type': 'text',
            'metadata': {},
            'text_preview': text[:500],
            'text_length': len(text),
        })

        yield self._sse_event({
            'type': 'log',
            'message': f'文本切分完成: 共 {len(chunks)} 个文本块',
            'total_chunks': len(chunks),
            'progress': 0.1,
        })
        report.processing_logs.append(f'文本切分完成: 共 {len(chunks)} 个文本块')

        for i, chunk in enumerate(chunks):
            detail: dict = {
                'source_name': name,
                'source_type': 'text',
                'chunk_index': i,
                'chunk_preview': chunk[:300],
                'chunk_length': len(chunk),
                'status': 'pending',
            }
            progress = 0.1 + 0.85 * (i / max(len(chunks), 1))
            yield self._sse_event({
                'type': 'chunk_start',
                'chunk_index': i,
                'total_chunks': len(chunks),
                'message': f'正在处理文本块 {i + 1}/{len(chunks)}...',
                'progress': round(progress, 3),
            })
            try:
                episode_name = f"{name}-chunk-{i}"
                merged_instructions = self._build_extraction_instructions(extraction_instructions)
                kwargs: dict = {
                    "name": episode_name,
                    "episode_body": chunk,
                    "source": EpisodeType.text,
                    "source_description": source_description or "Direct text input",
                    "reference_time": ref_time,
                    "custom_extraction_instructions": merged_instructions,
                }
                if group_id:
                    kwargs["group_id"] = group_id
                if entity_types:
                    kwargs["entity_types"] = entity_types
                if edge_types:
                    kwargs["edge_types"] = edge_types

                result = await self.graphiti.add_episode(**kwargs)
                report.episodes_created += 1
                detail.update({
                    'episode_name': episode_name,
                    'status': 'success',
                    'extracted_nodes': [getattr(n, 'name', '') for n in result.nodes[:20]],
                    'extracted_edges': [getattr(e, 'fact', '') for e in result.edges[:20]],
                    'nodes_count': len(result.nodes),
                    'edges_count': len(result.edges),
                })
                chunk_dedup = self._collect_dedup_from_result(result, i)
                report.dedup_summary.extend(chunk_dedup)
                dup_count = sum(1 for d in chunk_dedup if d['is_duplicate'])
                log_msg = (
                    f'文本块 {i + 1}/{len(chunks)} 入图成功: '
                    f'节点 {len(result.nodes)} 个, 关系 {len(result.edges)} 条'
                    f' | 消歧: {len(chunk_dedup)} 个实体, {dup_count} 个合并'
                )
                report.processing_logs.append(log_msg)
                progress_done = 0.1 + 0.85 * ((i + 1) / max(len(chunks), 1))
                yield self._sse_event({
                    'type': 'chunk_done',
                    'chunk_index': i,
                    'total_chunks': len(chunks),
                    'episodes_created': report.episodes_created,
                    'message': log_msg,
                    'progress': round(progress_done, 3),
                    'nodes_count': len(result.nodes),
                    'edges_count': len(result.edges),
                })
            except Exception as e:
                msg = f"Text chunk {i} failed: {e}"
                logger.error(msg)
                report.errors.append(msg)
                detail.update({'status': 'failed', 'error': str(e)})
                report.processing_logs.append(f'文本块 {i + 1}/{len(chunks)} 入图失败: {e}')
                yield self._sse_event({
                    'type': 'chunk_error',
                    'chunk_index': i,
                    'message': f'文本块 {i + 1} 失败: {e}',
                    'progress': round(0.1 + 0.85 * ((i + 1) / max(len(chunks), 1)), 3),
                })
            finally:
                report.chunk_details.append(detail)

        yield self._sse_event({'type': 'log', 'message': '构建完成', 'progress': 1.0})
        yield self._sse_event({'type': 'complete', 'result': report.model_dump()})
