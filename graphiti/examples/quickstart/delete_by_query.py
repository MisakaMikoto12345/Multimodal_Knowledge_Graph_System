"""
自然语言删除脚本：用自然语言描述要删除的内容，脚本会搜索并让你确认后删除
用法：修改下方 QUERY 变量，运行脚本，按提示确认删除
"""

import asyncio
import logging
import os
import sys
from logging import INFO
from pathlib import Path

import httpx
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dotenv import load_dotenv

from graphiti_core import Graphiti
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.edges import Edge, EntityEdge
from graphiti_core.llm_client import OpenAIClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.nodes import EntityNode, Node
from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF

logging.basicConfig(level=logging.WARNING)  # 只显示警告，减少干扰输出

load_dotenv()

# ─────────────────────────────────────────────
# 用自然语言描述你想删除的内容
# ─────────────────────────────────────────────
QUERY = '删除与 Kamala Harris 担任参议员相关的所有内容'  # ← 改这里

# 搜索结果数量上限
SEARCH_LIMIT = 10

# 连接配置
neo4j_uri = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
neo4j_user = os.environ.get('NEO4J_USER', 'neo4j')
neo4j_password = os.environ.get('NEO4J_PASSWORD', '20011107l')

openai_api_key = 'sk-knA2C06YIguHFgrHl7Y3sKimKk6OnmrUtvV3PMv2ZTA4qr8Z'
openai_base_url = 'https://sg.uiuiapi.com/v1'

# 使用 trust_env=False 的 httpx 客户端，完全绕过 Windows 系统代理设置
_http_client = httpx.AsyncClient(trust_env=False)
_openai_client = AsyncOpenAI(api_key=openai_api_key, base_url=openai_base_url, http_client=_http_client)

_llm_config = LLMConfig(
    api_key=openai_api_key,
    base_url=openai_base_url,
    model='gpt-4.1-mini',
    small_model='gpt-4.1-nano',
)
llm_client = OpenAIClient(config=_llm_config, client=_openai_client)
embedder = OpenAIEmbedder(
    config=OpenAIEmbedderConfig(api_key=openai_api_key, base_url=openai_base_url),
    client=_openai_client,
)
cross_encoder = OpenAIRerankerClient(config=_llm_config, client=_openai_client)


async def main():
    graphiti = Graphiti(
        neo4j_uri,
        neo4j_user,
        neo4j_password,
        llm_client=llm_client,
        embedder=embedder,
        cross_encoder=cross_encoder,
    )

    try:
        print(f'\n搜索查询："{QUERY}"\n')

        # ── 第一步：搜索相关的边（事实）──
        edge_results = await graphiti.search(QUERY, num_results=SEARCH_LIMIT)

        # ── 第二步：搜索相关的节点（实体）──
        node_config = NODE_HYBRID_SEARCH_RRF.model_copy(deep=True)
        node_config.limit = SEARCH_LIMIT
        node_results = await graphiti._search(query=QUERY, config=node_config)

        edges: list[EntityEdge] = edge_results
        nodes: list[EntityNode] = node_results.nodes

        if not edges and not nodes:
            print('未找到相关内容，无需删除。')
            return

        # ── 第三步：展示搜索结果，让用户确认 ──
        print('=' * 60)
        print(f'找到以下相关【事实/关系】（共 {len(edges)} 条）：')
        print('=' * 60)
        selected_edge_uuids = []
        for i, edge in enumerate(edges):
            print(f'\n[{i}] 事实：{edge.fact}')
            if edge.valid_at:
                print(f'    有效自：{edge.valid_at.strftime("%Y-%m-%d")}')
            if edge.invalid_at:
                print(f'    失效于：{edge.invalid_at.strftime("%Y-%m-%d")}')

        print('\n' + '=' * 60)
        print(f'找到以下相关【实体节点】（共 {len(nodes)} 个）：')
        print('=' * 60)
        for i, node in enumerate(nodes):
            summary_short = node.summary[:80] + '...' if len(node.summary) > 80 else node.summary
            print(f'\n[{i}] 节点：{node.name}')
            print(f'    摘要：{summary_short}')

        # ── 第四步：用户选择要删除的内容 ──
        print('\n' + '=' * 60)
        print('请选择要删除的内容（直接回车跳过该类型）：')

        edge_input = input(
            f'\n要删除哪些【事实】？输入编号（如 0,1,2），输入 all 删除全部，回车跳过：'
        ).strip()
        node_input = input(
            f'要删除哪些【节点】？输入编号（如 0,1），输入 all 删除全部，回车跳过：'
        ).strip()

        edges_to_delete: list[EntityEdge] = []
        nodes_to_delete: list[EntityNode] = []

        if edge_input.lower() == 'all':
            edges_to_delete = edges
        elif edge_input:
            indices = [int(x.strip()) for x in edge_input.split(',') if x.strip().isdigit()]
            edges_to_delete = [edges[i] for i in indices if i < len(edges)]

        if node_input.lower() == 'all':
            nodes_to_delete = nodes
        elif node_input:
            indices = [int(x.strip()) for x in node_input.split(',') if x.strip().isdigit()]
            nodes_to_delete = [nodes[i] for i in indices if i < len(nodes)]

        if not edges_to_delete and not nodes_to_delete:
            print('\n未选择任何内容，操作取消。')
            return

        # ── 第五步：最终确认 ──
        print('\n' + '=' * 60)
        print('即将删除以下内容：')
        for e in edges_to_delete:
            print(f'  事实：{e.fact}')
        for n in nodes_to_delete:
            print(f'  节点：{n.name}')

        confirm = input('\n确认删除？输入 yes 确认，其他任意键取消：').strip().lower()
        if confirm != 'yes':
            print('操作已取消。')
            return

        # ── 第六步：执行删除 ──
        if edges_to_delete:
            await Edge.delete_by_uuids(
                graphiti.driver, [e.uuid for e in edges_to_delete]
            )
            print(f'\n✓ 已删除 {len(edges_to_delete)} 条事实')

        if nodes_to_delete:
            await Node.delete_by_uuids(
                graphiti.driver, [n.uuid for n in nodes_to_delete]
            )
            print(f'✓ 已删除 {len(nodes_to_delete)} 个节点')

        print('\n删除完成。')

    finally:
        await graphiti.close()


if __name__ == '__main__':
    asyncio.run(main())
