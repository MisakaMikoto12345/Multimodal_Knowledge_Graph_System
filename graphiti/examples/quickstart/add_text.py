"""
增量写入脚本：将新文本追加写入已有知识图谱
用法：直接修改下方 NEW_EPISODES 列表，然后运行脚本即可
"""

import asyncio
import logging
import os
import sys
from datetime import datetime, timezone
from logging import INFO
from pathlib import Path

import httpx
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dotenv import load_dotenv

from graphiti_core import Graphiti
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.llm_client import OpenAIClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.nodes import EpisodeType

logging.basicConfig(
    level=INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

load_dotenv()

# ─────────────────────────────────────────────
# 在这里填写你要写入的新文本
# 每一条是一个 episode，可以添加多条
# ─────────────────────────────────────────────
NEW_EPISODES = [
    {
        'name': 'Freakonomics Radio 4',
        'content': (
            'After serving as California Attorney General, Kamala Harris successfully ran '
            'for the U.S. Senate in 2016, representing California. '
            'She was the second Black woman and the first South Asian woman elected to the Senate.'
        ),
        'type': EpisodeType.text,
        'description': 'podcast transcript',
        'time': datetime(2017, 1, 3, tzinfo=timezone.utc),
    },
    {
        'name': 'Freakonomics Radio 5',
        'content': (
            'Kamala Harris served as U.S. Senator from California from January 3, 2017 '
            'until January 18, 2021, when she resigned to become Vice President of the United States. '
            'She was inaugurated as the 49th Vice President on January 20, 2021, '
            'making her the first woman, the first Black American, and the first person '
            'of South Asian descent to hold the office.'
        ),
        'type': EpisodeType.text,
        'description': 'podcast transcript',
        'time': datetime(2021, 1, 20, tzinfo=timezone.utc),
    },
    {
        'name': 'Freakonomics Radio 6',
        'content': (
            'Gavin Newsom was reelected as Governor of California in November 2022, '
            'defeating Republican challenger Brian Dahle. '
            'Newsom had previously served as Mayor of San Francisco from January 8, 2004 '
            'to January 10, 2011, before becoming Lieutenant Governor.'
        ),
        'type': EpisodeType.text,
        'description': 'podcast transcript',
        'time': datetime(2022, 11, 8, tzinfo=timezone.utc),
    },
    {
        'name': 'Freakonomics Radio 7',
        'content': (
            'Both Kamala Harris and Gavin Newsom have deep roots in San Francisco politics. '
            'Harris served as San Francisco District Attorney from 2004 to 2011, '
            'overlapping with Newsom\'s tenure as Mayor of San Francisco during the same period. '
            'They are both members of the Democratic Party.'
        ),
        'type': EpisodeType.text,
        'description': 'podcast transcript',
        'time': datetime(2021, 3, 1, tzinfo=timezone.utc),
    },
]

# ─────────────────────────────────────────────
# 连接配置（与 quickstart_neo4j.py 保持一致）
# ─────────────────────────────────────────────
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
        logger.info(f'准备写入 {len(NEW_EPISODES)} 条数据...')

        for ep in NEW_EPISODES:
            logger.info(f'正在处理：{ep["name"]}')
            await graphiti.add_episode(
                name=ep['name'],
                episode_body=ep['content'],
                source=ep['type'],
                source_description=ep['description'],
                reference_time=ep['time'],
            )
            print(f'✓ 已写入：{ep["name"]}')

        print(f'\n全部完成，共写入 {len(NEW_EPISODES)} 条数据。')

    finally:
        await graphiti.close()
        logger.info('连接已关闭')


if __name__ == '__main__':
    asyncio.run(main())
