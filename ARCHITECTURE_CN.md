# 多模态知识图谱系统 — 完整架构设计

> 基于 Graphiti 框架，用自然语言即可构建、查询、维护个人/企业知识图谱

---

## 一、系统总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                        用户交互层 (Frontend)                        │
│   Web UI (Streamlit/Gradio)  │  CLI  │  MCP (Cursor/Claude)       │
└────────────────────────┬────────────────────────────────────────────┘
                         │ HTTP / WebSocket / MCP
┌────────────────────────▼────────────────────────────────────────────┐
│                     API 网关层 (FastAPI)                             │
│  /ingest  /search  /qa  /crawl  /graph  /upload  /status           │
└──┬──────────┬──────────┬──────────┬──────────┬─────────────────────┘
   │          │          │          │          │
   ▼          ▼          ▼          ▼          ▼
┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────────────┐
│多模态│ │知识图│ │问答  │ │网络  │ │ 图谱管理     │
│处理  │ │谱构建│ │引擎  │ │爬虫  │ │ (CRUD/可视化)│
│Pipeline│ │Engine│ │Engine│ │Engine│ │              │
└──┬───┘ └──┬───┘ └──┬───┘ └──┬───┘ └──────┬───────┘
   │        │        │        │             │
   ▼        ▼        ▼        ▼             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    Graphiti Core (核心引擎)                          │
│  add_episode / search / _search / build_communities / remove_episode│
└────────────────────────┬────────────────────────────────────────────┘
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
  ┌──────────┐    ┌──────────┐    ┌──────────────┐
  │ LLM 客户端│    │ Embedder │    │ 图数据库驱动  │
  │ (GPT/     │    │ (OpenAI/ │    │ (Neo4j/      │
  │  Gemini/  │    │  Voyage/ │    │  FalkorDB/   │
  │  Claude)  │    │  Gemini) │    │  Kuzu)       │
  └──────────┘    └──────────┘    └──────────────┘
```

---

## 二、六大子系统详细设计

---

### 子系统 1：多模态处理管道 (Multimodal Pipeline)

**职责**：将文本、图片、音频、视频统一转为结构化文本，交给 Graphiti 摄入。

```
用户上传文件
    │
    ▼
┌─────────────────────────────────────────┐
│          MediaRouter (路由分发)           │
│  根据 MIME type 分发到对应处理器          │
└─────┬───────┬───────┬───────┬───────────┘
      │       │       │       │
      ▼       ▼       ▼       ▼
  ┌──────┐┌──────┐┌──────┐┌──────┐
  │ Text ││Image ││Audio ││Video │
  │Handle││Handle││Handle││Handle│
  └──┬───┘└──┬───┘└──┬───┘└──┬───┘
     │       │       │       │
     │       ▼       ▼       ▼
     │   GPT-4o/   Whisper  视频→
     │   Gemini    API/     关键帧
     │   视觉理解  本地     抽取 +
     │            faster-   音轨
     │            whisper   分离
     │       │       │       │
     │       ▼       ▼       ▼
     │    结构化    转录     帧描述
     │    图片描述  文本     + 转录
     │       │       │       │
     └───────┴───────┴───────┘
                  │
                  ▼
        ┌──────────────────┐
        │  TextNormalizer   │
        │  统一文本格式化    │
        │  (分段/清洗/去噪) │
        └────────┬─────────┘
                 │
                 ▼
          List[Episode]
          交给 Graphiti
```

#### 各处理器技术选型

| 模态 | 处理器 | 主要技术 | 输出 |
|------|--------|----------|------|
| **文本** | `TextHandler` | 直接传入，支持 txt/md/pdf/docx | 分段后的纯文本 |
| **图片** | `ImageHandler` | GPT-4o vision / Gemini 2.5 Pro | 图片内容的自然语言描述 |
| **音频** | `AudioHandler` | OpenAI Whisper API / faster-whisper (本地) | 转录文本 + 时间戳 |
| **视频** | `VideoHandler` | ffmpeg 抽帧 + Whisper 音轨 + GPT-4o 帧描述 | 时间轴对齐的综合描述 |
| **PDF** | `PDFHandler` | PyMuPDF / pdfplumber (文本) + GPT-4o (扫描件OCR) | 结构化文本 |

#### 核心接口定义

```python
from abc import ABC, abstractmethod
from pydantic import BaseModel
from datetime import datetime

class ProcessedContent(BaseModel):
    """多模态处理器的统一输出"""
    text: str                          # 转换后的文本
    source_type: str                   # 原始类型: text/image/audio/video
    source_name: str                   # 原始文件名或来源标识
    metadata: dict                     # 额外元数据 (时长/分辨率/页码等)
    reference_time: datetime           # 内容的参考时间
    chunks: list[str] | None = None   # 预分段结果 (长文本场景)

class MediaHandler(ABC):
    """多模态处理器抽象基类"""

    @abstractmethod
    async def process(self, file_path: str, **kwargs) -> list[ProcessedContent]:
        """处理输入文件，返回一个或多个结构化文本块"""
        ...

    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """该处理器支持的文件扩展名"""
        ...

class MediaRouter:
    """根据文件类型路由到对应处理器"""

    def __init__(self):
        self._handlers: dict[str, MediaHandler] = {}

    def register(self, handler: MediaHandler):
        for ext in handler.supported_extensions():
            self._handlers[ext] = handler

    async def process(self, file_path: str, **kwargs) -> list[ProcessedContent]:
        ext = Path(file_path).suffix.lower()
        handler = self._handlers.get(ext)
        if not handler:
            raise ValueError(f"不支持的文件类型: {ext}")
        return await handler.process(file_path, **kwargs)
```

---

### 子系统 2：知识图谱构建引擎 (KG Build Engine)

**职责**：接收自然语言指令 + 数据，调用 Graphiti Core 完成图谱构建。

```
用户自然语言指令
  "把这篇论文的核心观点整理成知识图谱"
         │
         ▼
┌──────────────────────────────┐
│    InstructionParser          │
│    (LLM 理解用户意图)         │
│                              │
│  输出:                        │
│  - action: ingest/delete/     │
│            update/query       │
│  - entity_types: [自定义类型] │
│  - edge_types: [自定义关系]   │
│  - extraction_instructions    │
│  - group_id                   │
│  - source_description         │
└──────────┬───────────────────┘
           │
           ▼
┌──────────────────────────────┐
│    SchemaBuilder              │
│    根据用户描述动态生成        │
│    Pydantic entity/edge 模型  │
│                              │
│  "我要追踪人物和他们的职位"   │
│         ↓                    │
│  class Person(EntityModel):   │
│      title: str               │
│      organization: str        │
│                              │
│  class HoldsPosition(Edge):   │
│      start_date: datetime     │
│      end_date: datetime       │
└──────────┬───────────────────┘
           │
           ▼
┌──────────────────────────────┐
│    IngestionOrchestrator      │
│                              │
│  1. 调用多模态管道获取文本    │
│  2. 文本分段 (chunking)       │
│  3. 调用 graphiti.add_episode │
│     传入 entity_types,        │
│     edge_types,               │
│     custom_extraction_        │
│     instructions              │
│  4. 可选: build_communities   │
│  5. 返回摄入摘要报告          │
└──────────────────────────────┘
```

#### 关键设计：利用 Graphiti 已有扩展点

Graphiti 的 `add_episode` 已经支持：
- `entity_types`: 传入 Pydantic 模型列表，限定抽取的实体类型
- `edge_types`: 传入 Pydantic 模型列表，限定抽取的边类型
- `custom_extraction_instructions`: 字符串，附加到 LLM 抽取提示中
- `source_description`: 描述数据来源
- `group_id`: 隔离不同知识域

这些正好对应用户用自然语言描述的意图。**SchemaBuilder** 负责将自然语言翻译为这些参数。

---

### 子系统 3：智能问答引擎 (QA Engine)

**职责**：基于知识图谱进行自然语言问答，支持多轮对话。

```
用户提问
  "Kamala Harris 在什么时候担任加州总检察长？"
         │
         ▼
┌──────────────────────────────────────────────┐
│              QA Pipeline                      │
│                                              │
│  Step 1: 意图识别 & 查询改写                  │
│    - 判断: 事实查询 / 推理 / 对比 / 汇总      │
│    - 多轮对话: 融合历史上下文改写查询          │
│                                              │
│  Step 2: 混合检索                             │
│    ┌─────────────────────────────────┐        │
│    │ graphiti._search(              │        │
│    │   query=改写后的查询,           │        │
│    │   config=动态选择的搜索策略      │        │
│    │ )                              │        │
│    │ 返回: nodes + edges +          │        │
│    │       episodes + communities    │        │
│    └─────────────────────────────────┘        │
│                                              │
│  Step 3: 上下文组装                           │
│    - 将检索到的 facts/nodes/summaries         │
│      组装成 LLM 可理解的上下文                │
│    - 注入时序信息 (valid_at / invalid_at)     │
│                                              │
│  Step 4: LLM 生成回答                        │
│    - System prompt: 你是知识图谱问答助手       │
│    - Context: 检索到的图谱内容                │
│    - 要求: 回答基于图谱事实，标注来源          │
│                                              │
│  Step 5: 回答后处理                           │
│    - 附带引用的边/节点 UUID                   │
│    - 置信度评分                               │
│    - 可选: 生成追问建议                       │
└──────────────────────────────────────────────┘
```

#### 问答模式

| 模式 | 搜索策略 | 适用场景 |
|------|----------|----------|
| **精确事实查询** | `EDGE_HYBRID_SEARCH_CROSS_ENCODER` | "谁是加州州长？" |
| **实体探索** | `NODE_HYBRID_SEARCH_RRF` + BFS 扩展 | "告诉我关于 Gavin Newsom 的一切" |
| **关系推理** | `COMBINED_HYBRID_SEARCH_CROSS_ENCODER` + 图距离重排 | "Harris 和 Newsom 有什么关联？" |
| **时序查询** | 带 `valid_at` 过滤的搜索 | "2015年谁在担任加州总检察长？" |
| **汇总分析** | Community 搜索 + 节点聚合 | "加州政治生态概览" |

#### 核心接口

```python
class QARequest(BaseModel):
    question: str
    group_ids: list[str] | None = None
    conversation_history: list[dict] | None = None  # 多轮对话历史
    mode: str = "auto"  # auto/fact/explore/reasoning/temporal/summary

class QAResponse(BaseModel):
    answer: str
    confidence: float
    sources: list[SourceReference]       # 引用的边和节点
    follow_up_questions: list[str]       # 建议的追问
    graph_context: dict                  # 检索到的图谱上下文摘要

class SourceReference(BaseModel):
    type: str                # "edge" / "node" / "episode"
    uuid: str
    content: str             # fact 或 node summary
    valid_at: datetime | None
    invalid_at: datetime | None
```

---

### 子系统 4：网络爬虫引擎 (Web Crawl Engine)

**职责**：根据用户指令或图谱缺口，主动从网络获取信息并摄入图谱。

```
┌──────────────────────────────────────────────────────┐
│                  CrawlEngine                          │
│                                                      │
│  触发方式:                                            │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐   │
│  │ 用户指令  │  │ 定时任务  │  │ 图谱缺口检测     │   │
│  │ "去网上查 │  │ 每日更新  │  │ QA发现知识不足   │   │
│  │  一下..." │  │ 热点新闻  │  │ 主动补充         │   │
│  └────┬─────┘  └────┬─────┘  └────┬──────────────┘   │
│       └─────────────┴─────────────┘                   │
│                     │                                 │
│                     ▼                                 │
│  ┌──────────────────────────────────┐                 │
│  │  QueryPlanner                    │                 │
│  │  将意图转为搜索关键词 + URL列表   │                 │
│  │  (LLM 辅助生成搜索策略)          │                 │
│  └──────────┬───────────────────────┘                 │
│             │                                         │
│     ┌───────┴───────┐                                 │
│     ▼               ▼                                 │
│  ┌──────┐     ┌──────────┐                            │
│  │搜索引│     │ 定向爬取  │                            │
│  │擎API │     │ 指定URL   │                            │
│  │Serper│     │ Crawl4AI  │                            │
│  │/Tavily│    │ /Firecrawl│                            │
│  └──┬───┘     └──┬───────┘                            │
│     └─────┬──────┘                                    │
│           ▼                                           │
│  ┌──────────────────────────────────┐                 │
│  │  ContentExtractor                │                 │
│  │  - HTML → 清洁文本               │                 │
│  │  - 去广告/导航/重复              │                 │
│  │  - 提取正文 + 元数据             │                 │
│  │  - 图片下载 → ImageHandler       │                 │
│  └──────────┬───────────────────────┘                 │
│             │                                         │
│             ▼                                         │
│  ┌──────────────────────────────────┐                 │
│  │  RelevanceFilter                 │                 │
│  │  LLM 判断内容与目标的相关性       │                 │
│  │  过滤噪声，保留高质量内容         │                 │
│  └──────────┬───────────────────────┘                 │
│             │                                         │
│             ▼                                         │
│       交给 IngestionOrchestrator                      │
│       写入知识图谱                                    │
└──────────────────────────────────────────────────────┘
```

#### 爬虫技术选型

| 组件 | 推荐方案 | 备选方案 | 说明 |
|------|----------|----------|------|
| **搜索引擎** | Tavily API | Serper API / SerpAPI | 专为 AI 设计的搜索 API |
| **网页爬取** | Crawl4AI | Firecrawl / Playwright | 开源，支持 JS 渲染 |
| **内容提取** | Trafilatura | BeautifulSoup + readability | 学术级正文提取 |
| **相关性过滤** | LLM (GPT-4.1-mini) | Cross-encoder | 判断内容与目标相关性 |

#### 核心接口

```python
class CrawlRequest(BaseModel):
    query: str                           # 自然语言描述要抓取的内容
    urls: list[str] | None = None       # 可选: 指定 URL 列表
    max_pages: int = 10                  # 最大爬取页数
    depth: int = 1                       # 爬取深度
    group_id: str | None = None          # 写入的图谱分组
    auto_ingest: bool = True             # 是否自动写入图谱

class CrawlResult(BaseModel):
    pages_crawled: int
    pages_ingested: int
    episodes_created: list[str]          # 创建的 episode UUID 列表
    summary: str                         # LLM 生成的爬取摘要
```

---

### 子系统 5：图谱管理 (Graph Management)

**职责**：自然语言驱动的图谱 CRUD 操作和可视化。

```
用户自然语言指令
  "删除所有关于 Harris 担任参议员的信息"
  "把 Newsom 的职位更新为前州长"
  "合并 'Kamala' 和 'Kamala Harris' 这两个节点"
         │
         ▼
┌──────────────────────────────────────┐
│  NLGraphManager                      │
│                                      │
│  意图识别 → 操作映射:                 │
│  ┌──────────────────────────────┐    │
│  │ "删除..." → DELETE flow      │    │
│  │ "更新..." → UPDATE flow      │    │
│  │ "合并..." → MERGE flow       │    │
│  │ "查看..." → QUERY flow       │    │
│  │ "导出..." → EXPORT flow      │    │
│  └──────────────────────────────┘    │
│                                      │
│  DELETE flow:                        │
│    1. search(query) 找到相关边/节点   │
│    2. 展示给用户确认                  │
│    3. 执行 Edge.delete / Node.delete  │
│                                      │
│  UPDATE flow:                        │
│    1. 找到目标节点/边                 │
│    2. LLM 生成更新内容               │
│    3. 设置旧边 invalid_at            │
│    4. 创建新边                       │
│                                      │
│  MERGE flow:                         │
│    1. 找到重复节点                    │
│    2. 合并属性和关联边               │
│    3. 删除重复节点                    │
└──────────────────────────────────────┘
```

---

### 子系统 6：前端交互层 (Frontend)

**职责**：提供用户友好的操作界面。

#### 推荐技术栈: Streamlit (快速原型) 或 Next.js (生产级)

```
┌─────────────────────────────────────────────────────────┐
│                    Web UI 布局                           │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  顶部导航栏                                      │   │
│  │  [知识库列表 ▾]  [+ 新建知识库]  [设置]          │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  ┌──────────────┐  ┌───────────────────────────────┐   │
│  │              │  │                               │   │
│  │  左侧面板     │  │  主内容区                     │   │
│  │              │  │                               │   │
│  │  📁 数据源    │  │  Tab 1: 💬 对话问答           │   │
│  │  ├ 文件上传   │  │    聊天界面，支持多轮对话      │   │
│  │  ├ 网页抓取   │  │    回答附带来源引用            │   │
│  │  └ API导入    │  │                               │   │
│  │              │  │  Tab 2: 🕸️ 图谱可视化          │   │
│  │  📊 图谱统计  │  │    交互式节点-边可视化         │   │
│  │  ├ 节点: 156  │  │    支持缩放/拖拽/筛选         │   │
│  │  ├ 边: 423    │  │    点击节点查看详情            │   │
│  │  └ 社区: 12   │  │                               │   │
│  │              │  │  Tab 3: 📝 数据管理            │   │
│  │  ⚙️ 快捷操作  │  │    Episode 列表/搜索/删除      │   │
│  │  ├ 全文搜索   │  │    节点/边 的 CRUD 操作        │   │
│  │  ├ 导出图谱   │  │                               │   │
│  │  └ 清空重建   │  │  Tab 4: 🌐 网络采集           │   │
│  │              │  │    输入主题自动搜索采集         │   │
│  │              │  │    采集进度和结果预览           │   │
│  └──────────────┘  └───────────────────────────────┘   │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  底部: 多模态输入栏                               │   │
│  │  [📎 上传文件] [🎤 录音] [📷 拍照] [文字输入...]   │   │
│  │  [发送 ▶]                                        │   │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## 三、项目目录结构

```
graphiti-multimodal/
│
├── README.md
├── pyproject.toml
├── Makefile
├── docker-compose.yml               # Neo4j + 应用一键启动
├── .env.example
│
├── core/                             # 核心业务逻辑
│   ├── __init__.py
│   ├── config.py                     # 全局配置 (Pydantic Settings)
│   ├── client_factory.py             # 创建 LLM/Embedder/Graphiti 实例
│   │
│   ├── multimodal/                   # 子系统1: 多模态处理
│   │   ├── __init__.py
│   │   ├── router.py                 # MediaRouter
│   │   ├── base.py                   # MediaHandler ABC, ProcessedContent
│   │   ├── text_handler.py           # 文本/PDF/Markdown
│   │   ├── image_handler.py          # 图片 → GPT-4o vision
│   │   ├── audio_handler.py          # 音频 → Whisper
│   │   ├── video_handler.py          # 视频 → 帧抽取 + Whisper
│   │   └── chunker.py               # 智能文本分段
│   │
│   ├── ingestion/                    # 子系统2: 知识图谱构建
│   │   ├── __init__.py
│   │   ├── instruction_parser.py     # 自然语言指令 → 操作参数
│   │   ├── schema_builder.py         # 动态生成 entity/edge Pydantic 模型
│   │   └── orchestrator.py           # 摄入编排器
│   │
│   ├── qa/                           # 子系统3: 问答引擎
│   │   ├── __init__.py
│   │   ├── pipeline.py               # QA 主流程
│   │   ├── query_rewriter.py         # 查询改写 & 意图识别
│   │   ├── context_builder.py        # 上下文组装
│   │   └── answer_generator.py       # 回答生成 + 来源标注
│   │
│   ├── crawler/                      # 子系统4: 网络爬虫
│   │   ├── __init__.py
│   │   ├── engine.py                 # CrawlEngine 主控
│   │   ├── query_planner.py          # LLM 生成搜索策略
│   │   ├── searcher.py               # 搜索引擎 API 封装
│   │   ├── scraper.py                # 网页抓取 (Crawl4AI)
│   │   ├── content_extractor.py      # 正文提取 + 清洗
│   │   └── relevance_filter.py       # 相关性过滤
│   │
│   └── graph_manager/                # 子系统5: 图谱管理
│       ├── __init__.py
│       ├── nl_manager.py             # 自然语言驱动的 CRUD
│       ├── exporter.py               # 图谱导出 (JSON/CSV/RDF)
│       └── stats.py                  # 图谱统计信息
│
├── api/                              # API 层
│   ├── __init__.py
│   ├── main.py                       # FastAPI 应用入口
│   ├── deps.py                       # 依赖注入
│   ├── routers/
│   │   ├── ingest.py                 # /ingest 路由
│   │   ├── search.py                 # /search 路由
│   │   ├── qa.py                     # /qa 路由
│   │   ├── crawl.py                  # /crawl 路由
│   │   ├── graph.py                  # /graph CRUD 路由
│   │   └── upload.py                 # /upload 文件上传路由
│   └── models/                       # API 请求/响应模型
│       ├── ingest.py
│       ├── search.py
│       ├── qa.py
│       └── crawl.py
│
├── web/                              # 前端 (Streamlit 版)
│   ├── app.py                        # 主入口
│   ├── pages/
│   │   ├── chat.py                   # 对话问答页
│   │   ├── graph_view.py             # 图谱可视化页
│   │   ├── data_manage.py            # 数据管理页
│   │   └── web_crawl.py              # 网络采集页
│   └── components/
│       ├── file_uploader.py          # 多模态上传组件
│       ├── graph_visualizer.py       # 图谱可视化组件 (pyvis/d3)
│       └── source_card.py            # 来源引用卡片
│
└── tests/
    ├── test_multimodal/
    ├── test_ingestion/
    ├── test_qa/
    ├── test_crawler/
    └── test_graph_manager/
```

---

## 四、核心数据流

### 流程 A：多模态摄入全流程

```
用户: "把这段会议录音整理成知识图谱，重点关注人物和决策"
  │
  ├─ 1. InstructionParser 解析意图
  │    → action=ingest, entity_types=[Person, Decision],
  │      extraction_instructions="重点关注人物和决策"
  │
  ├─ 2. MediaRouter 路由到 AudioHandler
  │    → Whisper 转录 → "张总提出明年Q1启动项目X..."
  │
  ├─ 3. TextNormalizer 分段
  │    → [chunk1, chunk2, chunk3, ...]
  │
  ├─ 4. IngestionOrchestrator 调用 Graphiti
  │    → for chunk in chunks:
  │        graphiti.add_episode(
  │            name="会议录音-2025-02-26",
  │            episode_body=chunk,
  │            entity_types=[Person, Decision],
  │            custom_extraction_instructions="重点关注人物和决策",
  │            source=EpisodeType.text,
  │            source_description="会议录音转录",
  │            reference_time=meeting_time,
  │            group_id="project-x"
  │        )
  │
  └─ 5. 返回摄入报告
       → "已处理 45 分钟录音，提取 12 个实体，28 条关系"
```

### 流程 B：问答全流程

```
用户: "张总在会议上对项目X做了什么决策？"
  │
  ├─ 1. QueryRewriter
  │    → 意图: 事实查询
  │    → 改写: "张总 项目X 决策"
  │
  ├─ 2. graphiti._search(
  │       query="张总 项目X 决策",
  │       config=COMBINED_HYBRID_SEARCH_CROSS_ENCODER,
  │       group_ids=["project-x"]
  │    )
  │    → edges: [张总-提出-Q1启动, 张总-批准-预算200万, ...]
  │    → nodes: [张总, 项目X, ...]
  │
  ├─ 3. ContextBuilder 组装上下文
  │    → "根据知识图谱，以下是相关事实:
  │       1. 张总提出明年Q1启动项目X (2025-02-26)
  │       2. 张总批准项目X预算200万 (2025-02-26)
  │       ..."
  │
  ├─ 4. LLM 生成回答
  │    → "在2月26日的会议上，张总做了以下决策：
  │       1. 决定在明年Q1正式启动项目X
  │       2. 批准了200万的项目预算
  │       来源: 会议录音-2025-02-26"
  │
  └─ 5. 返回 QAResponse (含 sources 引用)
```

### 流程 C：网络爬取全流程

```
用户: "去网上查一下项目X涉及的技术栈最新发展"
  │
  ├─ 1. QueryPlanner (LLM)
  │    → 从图谱中找到项目X关联的技术: [React, FastAPI, Neo4j]
  │    → 生成搜索关键词: ["React 2025 最新特性", "FastAPI 最新版本", ...]
  │
  ├─ 2. Searcher (Tavily API)
  │    → 返回 top-10 相关网页 URL + 摘要
  │
  ├─ 3. Scraper (Crawl4AI)
  │    → 抓取网页正文
  │
  ├─ 4. RelevanceFilter (LLM)
  │    → 过滤掉无关内容，保留 6 篇高相关文章
  │
  ├─ 5. 交给 IngestionOrchestrator
  │    → 写入图谱，group_id="project-x"
  │
  └─ 6. 返回报告
       → "已从 6 个网页中提取信息，新增 18 个实体，45 条关系"
```

---

## 五、技术选型汇总

| 层级 | 组件 | 推荐技术 | 说明 |
|------|------|----------|------|
| **图数据库** | 存储 | Neo4j 5.26+ | 社区版免费，生态成熟 |
| **LLM** | 推理 | GPT-4.1-mini | 性价比最优，支持结构化输出 |
| **LLM** | 视觉 | GPT-4o / Gemini 2.5 Pro | 多模态理解 |
| **嵌入** | 向量 | text-embedding-3-small | Graphiti 默认 |
| **语音** | 转录 | OpenAI Whisper API | 准确率高；本地可用 faster-whisper |
| **视频** | 处理 | ffmpeg + opencv | 帧抽取、音轨分离 |
| **PDF** | 解析 | PyMuPDF + pdfplumber | 文本PDF；扫描件走 OCR |
| **爬虫** | 搜索 | Tavily API | AI 友好的搜索 API |
| **爬虫** | 抓取 | Crawl4AI | 开源，支持 JS 渲染 |
| **爬虫** | 提取 | Trafilatura | 高质量正文提取 |
| **后端** | API | FastAPI | 异步，自动文档 |
| **前端** | UI | Streamlit | 快速原型；生产用 Next.js |
| **可视化** | 图谱 | pyvis / vis-network | 交互式图谱渲染 |
| **任务队列** | 异步 | asyncio + 内存队列 | 轻量；大规模用 Celery + Redis |
| **配置** | 管理 | Pydantic Settings + .env | 类型安全的配置管理 |

---

## 六、依赖清单

```toml
[project]
name = "graphiti-multimodal"
version = "0.2.0"
requires-python = ">=3.10"
dependencies = [
    # 核心框架
    "graphiti-core>=0.28.0",

    # API
    "fastapi>=0.115.0",
    "uvicorn>=0.30.0",
    "python-multipart>=0.0.9",

    # LLM & AI
    "openai>=1.50.0",
    "httpx>=0.27.0",

    # 多模态处理
    "pymupdf>=1.24.0",
    "pdfplumber>=0.11.0",
    "python-docx>=1.1.0",
    "Pillow>=10.0.0",
    "pydub>=0.25.1",

    # 网络爬虫
    "tavily-python>=0.5.0",
    "trafilatura>=1.12.0",

    # 前端
    "streamlit>=1.38.0",
    "pyvis>=0.3.2",

    # 工具
    "python-dotenv>=1.0.0",
    "pydantic>=2.0.0",
    "pydantic-settings>=2.0.0",

    # Schema / Ontology
    "pyyaml>=6.0",
]

[project.optional-dependencies]
local-whisper = ["faster-whisper>=1.0.0"]
video = ["opencv-python>=4.10.0"]
crawl4ai = ["crawl4ai>=0.4.0"]
production = ["celery>=5.4.0", "redis>=5.0.0"]
dev = ["pytest>=8.0.0", "pytest-asyncio>=0.24.0", "ruff>=0.7.0"]
```

---

## 七、docker-compose.yml (一键部署)

```yaml
services:
  neo4j:
    image: neo4j:5.26-community
    ports:
      - "7474:7474"    # Web UI
      - "7687:7687"    # Bolt
    environment:
      NEO4J_AUTH: neo4j/your_password
      NEO4J_PLUGINS: '["apoc"]'
    volumes:
      - neo4j_data:/data

  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - NEO4J_URI=bolt://neo4j:7687
      - NEO4J_USER=neo4j
      - NEO4J_PASSWORD=your_password
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - OPENAI_BASE_URL=${OPENAI_BASE_URL:-}
    depends_on:
      - neo4j
    command: uvicorn api.main:app --host 0.0.0.0 --port 8000

  web:
    build: .
    ports:
      - "8501:8501"
    environment:
      - API_BASE_URL=http://api:8000
    depends_on:
      - api
    command: streamlit run web/app.py --server.port 8501

volumes:
  neo4j_data:
```

---

## 八、实现优先级路线图

### Phase 1：核心可用 (2-3 周)

| 优先级 | 任务 | 依赖 |
|--------|------|------|
| P0 | `client_factory.py` — 统一创建 Graphiti 实例 (含 trust_env=False) | 无 |
| P0 | `text_handler.py` — 纯文本/PDF 处理 | 无 |
| P0 | `orchestrator.py` — 基础摄入流程 | text_handler |
| P0 | `qa/pipeline.py` — 基础问答 | graphiti.search |
| P1 | `api/main.py` + 基础路由 | orchestrator, qa |
| P1 | `web/app.py` — 最小可用 UI | api |

### Phase 2：多模态完整 (2-3 周)

| 优先级 | 任务 | 依赖 |
|--------|------|------|
| P0 | `image_handler.py` — 图片理解 | GPT-4o |
| P0 | `audio_handler.py` — 语音转文字 | Whisper |
| P1 | `video_handler.py` — 视频处理 | ffmpeg + image + audio |
| P1 | `instruction_parser.py` — 自然语言指令解析 | LLM |
| P1 | `schema_builder.py` — 动态 Schema 生成 | LLM |

### Phase 3：网络爬虫 + 高级功能 (2-3 周)

| 优先级 | 任务 | 依赖 |
|--------|------|------|
| P0 | `crawler/engine.py` — 爬虫主流程 | Tavily + Crawl4AI |
| P1 | `nl_manager.py` — 自然语言图谱管理 | graphiti |
| P1 | `graph_visualizer.py` — 交互式可视化 | pyvis |
| P2 | 多轮对话支持 | qa pipeline |
| P2 | 定时爬取任务 | crawler |

---

## 九、关键设计决策说明

### 1. 为什么所有模态最终都转为文本？

Graphiti 的核心优势在于**文本 → 知识图谱**的管道（LLM 实体抽取 + 去重 + 时序管理）。这个管道已经过充分验证。将多模态统一转为文本后，可以**完全复用** Graphiti 的抽取、去重、搜索、社区发现等全部能力，而不需要修改核心框架。

### 2. 为什么用 Graphiti 而不是自己从头构建？

- 已实现双时序模型（事件发生时间 + 摄入时间）
- 已实现增量更新（无需批量重算）
- 已实现混合检索（语义 + BM25 + 图遍历）
- 已实现矛盾处理（时序边失效）
- 已实现社区发现
- 已实现自定义 Schema (entity_types / edge_types)
- 已实现 LLM/Embedder 可插拔架构

### 3. 为什么搜索 API 用 Tavily 而不是直接用 Google？

Tavily 专为 AI Agent 设计，返回结构化的搜索结果（标题、URL、内容摘要、相关度评分），无需自行解析 HTML 搜索结果页。API 调用简单，成本可控。

### 4. 前端为什么推荐 Streamlit？

学术/原型阶段 Streamlit 能最快出成果。它内置文件上传、聊天组件、会话状态管理。如果后续需要部署生产，可以将前端替换为 Next.js + React，后端 API 保持不变。
