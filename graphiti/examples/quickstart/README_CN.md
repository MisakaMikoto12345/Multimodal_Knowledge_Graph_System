# Graphiti 快速入门示例

本示例演示了 Graphiti 的基本功能，包括：

1. 连接到 Neo4j 或 FalkorDB 数据库
2. 初始化 Graphiti 的索引和约束
3. 向图谱添加数据片段（Episode）
4. 使用语义和关键词匹配搜索图谱
5. 利用最佳搜索结果的源节点 UUID 进行基于图距离的重排序，探索图感知搜索
6. 使用预定义的搜索方案进行节点搜索

## 前置条件

- Python 3.9+
- OpenAI API 密钥（设置为 `OPENAI_API_KEY` 环境变量）
- **使用 Neo4j 时**：
  - 已安装并运行 Neo4j Desktop
  - 已在 Neo4j Desktop 中创建并启动本地 DBMS
- **使用 FalkorDB 时**：
  - FalkorDB 服务器正在运行（设置方式请参阅 [FalkorDB 文档](https://docs.falkordb.com)）
- **使用 Amazon Neptune 时**：
  - Amazon 服务器正在运行（设置方式请参阅 [Amazon Neptune 文档](https://aws.amazon.com/neptune/developer-resources/)）


## 设置说明

1. 安装所需依赖：

```bash
pip install graphiti-core
```

2. 设置环境变量：

```bash
# LLM 和嵌入所需
export OPENAI_API_KEY=your_openai_api_key

# 可选的 Neo4j 连接参数（以下为默认值）
export NEO4J_URI=bolt://localhost:7687
export NEO4J_USER=neo4j
export NEO4J_PASSWORD=password

# 可选的 FalkorDB 连接参数（以下为默认值）
export FALKORDB_URI=falkor://localhost:6379

# 可选的 Amazon Neptune 连接参数
NEPTUNE_HOST=your_neptune_host
NEPTUNE_PORT=your_port_or_8182
AOSS_HOST=your_aoss_host
AOSS_PORT=your_port_or_443

# 如需使用不同的数据库，请修改脚本中的驱动构造函数
```

提示：Amazon Neptune 主机字符串请使用以下格式：
* Neptune Database：`neptune-db://<集群端点>`
* Neptune Analytics：`neptune-graph://<图标识符>`

3. 运行示例：

```bash
python quickstart_neo4j.py

# 使用 FalkorDB
python quickstart_falkordb.py

# 使用 Amazon Neptune
python quickstart_neptune.py
```

## 本示例演示的内容

- **图谱初始化**：在 Neo4j、Amazon Neptune 或 FalkorDB 中设置 Graphiti 的索引和约束
- **添加数据片段**：添加文本内容，这些内容将被分析并转换为知识图谱的节点和边
- **边搜索功能**：执行混合搜索，结合语义相似度和 BM25 检索来查找关系（边）
- **图感知搜索**：使用最佳搜索结果的源节点 UUID，基于图距离对额外的搜索结果进行重排序
- **使用方案的节点搜索**：使用预定义的搜索配置（如 NODE_HYBRID_SEARCH_RRF）直接搜索节点而非边
- **结果处理**：了解搜索结果的结构，包括事实、节点和时序元数据

## 后续步骤

运行完本示例后，你可以：

1. 修改数据片段内容，添加你自己的信息
2. 尝试不同的搜索查询，探索知识提取效果
3. 尝试不同的中心节点，进行基于图距离的重排序
4. 尝试 `graphiti_core.search.search_config_recipes` 中的其他预定义搜索方案
5. 探索其他目录中更高级的示例

## 故障排除

### "Graph not found: default_db" 错误

如果遇到错误 `Neo.ClientError.Database.DatabaseNotFound: Graph not found: default_db`，这是因为驱动尝试连接到一个不存在的数据库。

**解决方案：**
Neo4j 驱动默认使用 `neo4j` 作为数据库名称。如果需要使用不同的数据库，请修改脚本中的驱动构造函数：

```python
# 在 quickstart_neo4j.py 中，将：
driver = Neo4jDriver(uri=neo4j_uri, user=neo4j_user, password=neo4j_password)

# 改为指定不同的数据库：
driver = Neo4jDriver(uri=neo4j_uri, user=neo4j_user, password=neo4j_password, database="your_db_name")
```

## 理解输出结果

### 边搜索结果

边搜索结果包含 EntityEdge 对象，具有以下属性：

- UUID：边的唯一标识符
- Fact（事实）：从数据片段中提取的事实
- Valid at / Invalid at（有效期/失效期）：事实为真的时间段（如有）
- Source/Target Node UUIDs（源/目标节点 UUID）：知识图谱中实体之间的连接

### 节点搜索结果

节点搜索结果包含 EntityNode 对象，具有以下属性：

- UUID：节点的唯一标识符
- Name（名称）：实体的名称
- Content Summary（内容摘要）：节点内容的摘要
- Node Labels（节点标签）：节点的类型（例如 Person、Organization）
- Created At（创建时间）：节点的创建时间
- Attributes（属性）：与节点关联的附加属性
