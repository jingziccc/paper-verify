# 技术说明

## 项目定位

PaperVerify 是面向科研文献与论文实验表的可核验问答与主张核验系统，吸收并改进开源科研 Agent **[PaperQA2](https://github.com/Future-House/paper-qa)** 的 RCS 相关性评分与强引用校验范式，基于 **LangGraph + OpenAI SDK + 官方 MCP SDK** 构建，核心逻辑精简为 7 个模块。

```mermaid
flowchart LR
    DOC["PDF / Markdown 表格文档"] --> IDX["表文双层切分\n(src/retrieval.py)"]
    IDX --> RET["BM25 + TF-IDF/向量 RRF\n+ 文档路由"]
    Q["用户问题"] --> PARSE["LangGraph: parse\n(显式锚点快速路由 / 约束抽取)"]
    PARSE --> RET
    RET --> VERIFY["LangGraph: verify\n(五态结构化口径审计)"]
    VERIFY -->|MISSING 且未超上限| REWRITE["LangGraph: rewrite\n(定向补查 + Jaccard 去重)"]
    REWRITE --> VERIFY
    VERIFY -->|MATCH 且需算术| CALC["LangGraph: calc\n(Python AST 白名单沙箱)"]
    CALC --> OUT["结论、出处与实时思考流"]
    VERIFY -->|读数 / CONFLICT / UNSUPPORTED / AMBIGUOUS| OUT
```

## 源码结构（7 个核心模块）

| 模块 | 职责与关键技术 | 源码 |
| --- | --- | --- |
| 数据契约 | Pydantic 强类型模型（`QueryConstraints`、`VerificationDecision`、`FinalResponse`）与 LangGraph `AgentState` | [src/schemas.py](../src/schemas.py) |
| 核心状态图 | 官方 `langgraph.graph.StateGraph` + `MemorySaver`、`graph.stream()` 实时节点推送、官方 `openai` SDK（JSON 校验 + 1 次定向修复 + 流式输出）与滑动工作记忆压缩 | [src/agent.py](../src/agent.py) |
| 解析与检索 | PyMuPDF PDF 正文/三线表解析、表文双层整表切分、本地双语 `BM25 + TF-IDF RRF` 混合检索、文档元数据路由与可选远端 Embedding/Rerank | [src/retrieval.py](../src/retrieval.py) |
| 安全算术沙箱 | Python `ast` 白名单算术求值器（拦截危险调用与超大幂次），口径冲突时代码层强拦截 `SCOPE_CONFLICT_BLOCKED` | [src/tools.py](../src/tools.py) |
| 官方 MCP Server | 官方 `mcp` Python SDK（`@mcp.tool()`，兼容 v2 `MCPServer` 与 v1 `FastMCP`），以 `stdio` 暴露 `list_documents / hybrid_search / python_calc / verify_claim` | [src/mcp_server.py](../src/mcp_server.py) |
| 三组并发评测 | `naive_rag` / `table_rag` / `verify_agent` 三组并发对照评测、分题型严格判分与 Markdown / JSONL 报告导出 | [src/evaluator.py](../src/evaluator.py) |
| Web 服务与记忆 | FastAPI + SQLite 后端，支持 PDF 上传热建索引、`/api/chat/stream` SSE 实时流、事实隔离长期偏好记忆与离线大屏导出 | [src/server.py](../src/server.py)、[web/index.html](../web/index.html)、[cli.py](../cli.py) |

## 端到端链路示例

以「PHF-Crop 在 LLaVA-1.5-7B 的 VSTAR 任务上，相比表现最好的 ViCrop 对照提高了多少分？」为例：
1. `parse`：抽取文档线索 `phf_crop`、模型 `LLaVA-1.5-7B`、任务 `VSTAR` 与基线 `ViCrop`。
2. `retrieve`：混合检索 + 文档路由命中完整主结果表 `phf_crop::table_007`。
3. `verify`：五态审计确认双方均为 `accuracy (%)` 同口径，输出 `status=MATCH` 与表达式 `68.06 - 61.78`。
4. `calc`：受限 AST 沙箱精确算出 `6.28`，随出处 `phf_crop::table_007` 通过 SSE 流式返回。

若改问「LLaVA-1.5-7B 在 DocVQA 上使用 PHF-Crop 的准确率（Accuracy）是多少？」：`verify` 识别原文 DocVQA 实际采用 `ANLS`（32.38%）而非 `Accuracy`，直接输出 `status=CONFLICT` 并禁用算术工具，防止套用错误口径。

## 运行边界与验证

- 已在 macOS (Apple Silicon) / Python 3.12 上验证：`pytest -v` 全部 **6/6** 核心单测通过（含 PaperQA2 风格 RCS 低相关性拒答与编造引用自动清洗），并在公开科研基准 **EMNLP 2020 SciFact**（`61.1% → 65.6% → 91.1%`）与 **EMNLP 2023 SCITAB**（`43.3% → 56.0% → 64.0%`）上完成真实三组对照实测。
- 检索层支持双语 `BM25 + 向量 RRF` 与 Cross-Encoder 重排；未配置远端向量/重排服务时自动回退至本地 `BM25 + TF-IDF RRF`。
- 离线 `--mock` 模式仅用于无 Key 单测与界面体验；真实问答效果取决于所接 LLM 能力与文档解析质量。
