# NL2SQL 子系统

该目录提供 ReportAgent 的只读自然语言查询服务。运行时由 LangChain Agent 调度字段文档检索、Neo4j 关联路径、SQL 执行和业务规则检索；SQL 在进入数据库前同时经过词法与 AST 校验，并受表白名单、行数、文本长度和超时限制。

## 环境

项目使用 Conda 环境 `sqldata`（Python 3.10）：

```powershell
conda activate sqldata
cd E:\Work\ReportAgent
python -m pip install -e ".[training,dev]"
Copy-Item .env.example .env
```

在 `.env` 中填写真实配置。`DB_URI` 必须使用专用只读账号；服务启动时默认检查白名单表上的写入与控制权限，检查失败会拒绝就绪。不要把 `.env`、模型权重、向量库或评测输出提交到仓库。

## 初始化本地产物

```powershell
# 下载并记录本地模型版本
python -m NL2SQL.scripts.download_models

# 生成或检查 Schema 缓存
python -m NL2SQL.get_schema_cache
python -m NL2SQL.get_schema_cache --check-only

# 根据 docs/schema_doc.md 构建字段向量库
python -m NL2SQL.rag.embedder

# 可选：确认目标 MySQL 实例后重建规则库（命令包含删表）
python -m NL2SQL.run_waterknow --force

# Neo4j 启动后构建带命名空间的 Schema 图
python -m NL2SQL.knowledge_graph.graph_builder
```

规则库的数据源读取逻辑见 `rag/loader.py`。向量库重建采用稳定文档 ID，并在新文档写入成功后清理过期记录。从无命名空间的旧图升级后，必须重新执行图构建命令；构建器在单个事务内替换当前 `NEO4J_GRAPH_NAMESPACE`，不会删除整个 Neo4j 数据库，失败时旧图保持可用。

## 启动与调用

```powershell
python -m uvicorn NL2SQL.agent_mod:app --host 127.0.0.1 --port 8001
```

`GET /health` 只有在 Agent 初始化及数据库探测成功时返回 200，否则返回 503。`POST /nl2sql` 请求格式：

```json
{"query":"查询昨天各站点最大雨量","session_id":"user-42"}
```

配置 `NL2SQL_SERVICE_API_KEY` 后，教师/学生服务请求与教师服务的 `DELETE /sessions/{session_id}` 都必须携带 `X-API-Key`。生产多进程部署应配置 Redis；未配置时，会话仅存在当前进程内并按容量淘汰。

## 验证

```powershell
python -m pytest
python -m ruff check .
python -m NL2SQL.finetune.preflight --mode teacher
```

正式评测集至少需要 50 条经人工确认的 `expected_sql`。仓库中的少量 JSONL 只用于格式和冒烟测试，不能作为准确率结论。
