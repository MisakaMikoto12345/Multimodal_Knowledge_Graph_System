# 多模态知识图谱系统

基于 [Graphiti](https://github.com/getzep/graphiti) 构建的端到端多模态知识图谱平台，支持从文本、图片、音频、视频等多种数据源自动提取实体和关系，构建时序知识图谱，并提供智能问答、本体管理、质量控制和图谱管理功能。

## 系统架构

```
┌──────────────────┐     HTTP      ┌──────────────────┐     Bolt     ┌─────────┐
│  Streamlit 前端   │ ───────────> │  FastAPI 后端     │ ──────────> │  Neo4j   │
│  (localhost:8501) │              │  (localhost:8000) │             │  (7687)  │
└──────────────────┘              └──────────────────┘             └─────────┘
                                         │
                                         │ API 调用
                                         ▼
                                  ┌──────────────┐
                                  │ OpenAI API   │
                                  │ (LLM + 嵌入)  │
                                  └──────────────┘
```

## 功能特性

### 前端页面

| 页面 | 功能 |
|------|------|
| 💬 对话问答 | 基于知识图谱的智能问答，支持多种模式（事实查询、探索、推理、时序、总结） |
| 🏗️ 图谱构建 | 从文本、图片、音频、视频构建知识图谱，支持补充上下文和提取指令 |
| 🕸️ 图谱可视化 | 查看图谱统计信息，跳转 Neo4j Browser 交互式探索图谱 |
| 📊 图谱管理 | 用自然语言管理图谱（查询、删除、导出），搜索图谱内容 |
| 🧬 本体管理 | 管理领域本体 Schema，定义实体类型和关系类型 |
| ✅ 质量控制 | 检测图谱质量问题（孤立节点、重复实体、缺失关系等） |
| 🚀 高级功能 | 网络爬虫、知识推理、RDF 导出、定时更新等高级操作 |

### 核心能力

- **多模态处理**：文本 / 图片(GPT-4o Vision) / 音频(Whisper) / 视频(ffmpeg + 关键帧分析)
- **智能问答**：基于图谱的多模式问答（事实、探索、推理、时序、总结）
- **本体管理**：YAML 驱动的领域本体定义，支持实体类型、关系类型、同义词映射
- **质量控制**：自动检测图谱质量问题并提供修复建议
- **实体消歧**：自动识别并融合重复实体
- **知识推理**：基于图谱结构的推理与知识发现
- **图谱导出**：支持 JSON / CSV / RDF 格式导出

## 多模态处理流程

| 数据类型 | 处理方式 |
|----------|----------|
| 文本 | 直接分块 → Graphiti 提取实体和关系 |
| 图片 | GPT-4o Vision 理解图片内容 → 生成文本描述 → 分块入图 |
| 音频 | OpenAI Whisper 语音转录 → 分块入图 |
| 视频 | ffmpeg 分离音频 + 抽取关键帧 → Whisper 转录 + GPT-4o 分析关键帧 → 合并文本 → 分块入图 |

## 环境要求

- Python 3.10+
- Neo4j 数据库（默认端口 7687/7474）
- OpenAI API Key（或兼容的代理服务）
- ffmpeg（视频处理需要，可通过 `winget install Gyan.FFmpeg` 安装）

## 快速开始

### 1. 安装 Graphiti 核心库（从源码）

```bash
cd graphiti
pip install -e .
```

### 2. 安装项目依赖

```bash
cd ..  # 回到项目根目录
pip install -e .
```

可选依赖：

```bash
pip install -e ".[local-whisper]"  # 本地语音转录（不消耗 API 额度）
pip install -e ".[video]"         # 视频处理（opencv）
pip install -e ".[crawl4ai]"      # 高级网页爬取
pip install -e ".[dev]"           # 开发工具（pytest, ruff）
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env` 并填写：

```bash
cp .env.example .env
```

关键配置项：

```env
# OpenAI API（必填）
OPENAI_API_KEY=sk-your-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4.1-mini

# Neo4j 数据库（必填）
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password

# 网络爬虫（可选）
TAVILY_API_KEY=tvly-your-api-key
```

### 4. 启动服务

需要同时启动**后端 API** 和**前端 Streamlit**：

```bash
# 终端 1：启动后端 API
make run-api

# 终端 2：启动前端
make run-web
```

或手动运行：

```bash
# 终端 1
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000

# 终端 2
python -m streamlit run web/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
```

### 5. 访问

- 前端界面：http://localhost:8501
- 后端 API 文档：http://localhost:8000/docs
- Neo4j Browser：http://localhost:7474/browser/

## Docker 部署

一键启动 Neo4j + API + 前端：

```bash
# 启动所有服务
make docker-up
# 或
docker compose up -d

# 停止
make docker-down
```

## 常用命令

| 命令 | 说明 |
|------|------|
| `make install` | 安装项目依赖 |
| `make dev` | 安装开发依赖 |
| `make run-api` | 启动后端 API（带热重载） |
| `make run-web` | 启动 Streamlit 前端 |
| `make format` | 代码格式化（ruff） |
| `make lint` | 代码检查（ruff） |
| `make test` | 运行测试 |
| `make docker-up` | Docker 一键启动 |
| `make docker-down` | 停止 Docker 服务 |

## 项目结构

```
├── api/                        # FastAPI 后端
│   ├── main.py                 # 应用入口
│   ├── deps.py                 # 依赖注入
│   ├── routers/                # API 路由
│   │   ├── ingest.py           # 图谱构建
│   │   ├── upload.py           # 文件上传
│   │   ├── search.py           # 图谱搜索
│   │   ├── qa.py               # 智能问答
│   │   ├── graph.py            # 图谱 CRUD
│   │   ├── crawl.py            # 网络爬虫
│   │   ├── ontology.py         # 本体管理
│   │   ├── quality.py          # 质量控制
│   │   └── advanced.py         # 高级功能
│   └── models/                 # 请求/响应模型
│
├── core/                       # 核心业务逻辑
│   ├── config.py               # 全局配置
│   ├── client_factory.py       # Graphiti/LLM 客户端工厂
│   ├── multimodal/             # 多模态处理（文本/图片/音频/视频）
│   ├── ingestion/              # 图谱构建编排器
│   ├── qa/                     # 问答管道
│   ├── crawler/                # 网络爬虫引擎
│   ├── graph_manager/          # 图谱管理（统计、自然语言操作、导出）
│   ├── entity/                 # 实体消歧与融合
│   ├── schema/                 # 本体 Schema 管理
│   ├── quality/                # 图谱质量检测
│   ├── storage/                # 推理、缓存、RDF 导出
│   ├── update/                 # 定时更新与过期管理
│   └── knowledge/              # 上下文元数据
│
├── web/                        # Streamlit 前端
│   ├── app.py                  # 首页
│   └── pages/                  # 各功能页面（7 个）
│
├── schemas/                    # 领域本体定义
│   └── business.yaml           # 业务领域 Schema
│
├── graphiti/                   # Graphiti 核心库（源码）
│
├── pyproject.toml              # 项目依赖定义
├── Makefile                    # 常用命令
├── Dockerfile                  # Docker 镜像
├── docker-compose.yml          # Docker Compose 编排
├── ARCHITECTURE_CN.md          # 详细架构设计文档
├── .env.example                # 环境变量模板
└── .gitignore                  # Git 忽略规则
```

## 技术栈

| 层级 | 技术 |
|------|------|
| 图数据库 | Neo4j 5.26+ |
| 图谱引擎 | Graphiti Core |
| LLM | GPT-4.1-mini / GPT-4o |
| 嵌入模型 | text-embedding-3-small |
| 语音转录 | OpenAI Whisper API / faster-whisper |
| 视频处理 | ffmpeg + opencv |
| 网页爬虫 | Tavily API + Trafilatura |
| 后端 | FastAPI + Uvicorn |
| 前端 | Streamlit |
| 文档解析 | PyMuPDF + pdfplumber + python-docx |

## 许可证

本项目仅供学习研究使用。Graphiti 核心库遵循其原始 [Apache 2.0 许可证](https://github.com/getzep/graphiti/blob/main/LICENSE)。
