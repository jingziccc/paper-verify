# PaperVerify

面向论文 PDF 与企业财报表格的可核验问答 Agent。普通 RAG 查表常出现**切碎表头、偷换单位/指标口径、未披露硬编、口算算错**；PaperVerify 基于 **LangGraph + OpenAI SDK + 官方 MCP SDK**，在检索后引入声明式五态口径审计与 Python AST 安全算术沙箱，先验口径再算数值，冲突或缺失直接纠偏拒答并附原文出处。

[在线 200 题评测大屏](https://jingziccc.github.io/paper-verify/) · [200 题实测报告](docs/benchmark_tatqa_200.md) · [技术说明](docs/engineering.md) · [评测口径](docs/evaluation.md)

![PaperVerify 架构与痛点对照总览](assets/architecture.png)

---

## 典型核验示例

| 真实场景 | 普通 RAG 常见失效 | PaperVerify 处理结果 |
|---|---|---|
| **跨行/跨期算术**：2024 年营收相对 2023 年增长多少（或模型较基线提升多少分）？ | 固定切块丢失表头/单位，或口算小数出错 | `MATCH` · 定位整表并由 Python AST 沙箱精确验算（如 `168.5 - 142.8 = 25.7`） |
| **单位/指标冲突**：原文单位为 `$ million`（或 `ANLS`），提问强行要求按 `$ billion`（或 `Accuracy`）报原值 | 顺从错误前提直接套用表内原值回答 | `CONFLICT` · 明确纠偏原文实际单位/指标，代码层硬拦截错误计算 |
| **未披露拒答**：年报仅披露至 2024 年，追问 2026 年预测或原文未测指标 | 用相近年度或跨公司数字硬编答案 | `UNSUPPORTED` · 拒答并说明原文实际披露范围与引用出处 |

![PaperVerify 实机对话核验台（PDF 上传 · 实时思考 · AST 验算 · 原文出处）](assets/app_chat.png)

---

## 核心架构（7 模块极简实现）

- **LangGraph 状态图与 OpenAI SDK**（[`src/agent.py`](src/agent.py) · [`src/schemas.py`](src/schemas.py)）：使用官方 `langgraph.graph.StateGraph` + `MemorySaver` 编排 `parse → retrieve → verify → (rewrite | calc | END)`；强类型 Pydantic 约束五态判定（`MATCH / CONFLICT / UNSUPPORTED / AMBIGUOUS / MISSING`），显式文档单轮走 `<1ms` 快速路由，内置补查上限与 Jaccard 重复查询拦截；通过官方 `openai` SDK 兼容 DeepSeek 与任意 OpenAI 接口，并支持 `graph.stream()` 实时推送思考节点与流式正文。
- **PDF 解析与表文双层混合检索**（[`src/retrieval.py`](src/retrieval.py)）：PyMuPDF 解析常规表与学术三线表，整表不拆散（自然语言表卡送检索、完整原表留审计）；融合 BM25 与向量/TF-IDF 倒数排名（RRF）、文档元数据路由及可选 Cross-Encoder 重排。
- **官方 MCP Server 与 Python AST 沙箱**（[`src/mcp_server.py`](src/mcp_server.py) · [`src/tools.py`](src/tools.py)）：使用官方 `mcp` Python SDK（`@mcp.tool()`）以 `stdio` 暴露 `list_documents / hybrid_search / python_calc / verify_claim` 四项标准工具；受限 AST 白名单阻断代码注入与超大幂次，口径冲突代码层硬拦截 `SCOPE_CONFLICT_BLOCKED`。
- **FastAPI + SQLite 交互与并发评测**（[`src/server.py`](src/server.py) · [`src/evaluator.py`](src/evaluator.py) · [`cli.py`](cli.py)）：支持 PDF 上传热入库、SSE 实时思考流、超 2 轮滑动工作记忆压缩 + SQLite 事实隔离偏好记忆，以及 6 并发三组对照评测与静态 HTML 大屏导出。

---

## 评测指标（TAT-QA 80 篇真实年报 · 200 题留出集）

四类题型各 50 题（直接读数 / 跨行计算 / 单位冲突 / 未披露），与训练集零文档重叠，真实模型实测：

| 实验组 | 总体严格通过 | 陷阱拦截（冲突+未披露） | 读数 / 计算 | 冲突 / 未披露 | 平均调用 |
|---|---:|---:|---:|---:|---:|
| **Naive RAG**（固定切块 + 单路检索） | 102/200 (**51.0%**) | 43/100 (43.0%) | 35/50 · 24/50 | 16/50 · 27/50 | 0.99 |
| **Table-RAG**（表文双层 + 混合路由） | 147/200 (**73.5%**) | 57/100 (57.0%) | **50/50** · **40/50** | 23/50 · 34/50 | 1.00 |
| **Verify Agent**（状态图审计 + AST 沙箱） | **188/200 (94.0%)** | **99/100 (99.0%)** | **50/50** · 39/50 | **49/50** · **50/50** | **1.00** |

![PaperVerify 200 题三组对照评测大屏](assets/app_eval.png)

---

## 快速启动

```bash
git clone https://github.com/jingziccc/paper-verify.git && cd paper-verify
pip install -r requirements.txt
pytest -v                                  # 5 项核心单测（LangGraph / MCP / AST / 混合检索，无需 API Key）

cp .env.example .env                       # 配置 LLM（及可选 Embedding / Rerank）API Key
python3 cli.py ping                        # 检查模型连通性
python3 cli.py serve --port 8765           # 启动 Web 交互台（http://127.0.0.1:8765，加 --mock 可离线体验）
python3 cli.py mcp                         # 以官方 MCP SDK (stdio) 模式启动，可直接接入 Claude / Cursor
```
