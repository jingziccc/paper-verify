<div align="center">

# PaperVerify

**Evidence-First Scientific Literature & Experimental Table Verification Agent**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-0E7490?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![MCP SDK](https://img.shields.io/badge/Protocol-Official%20MCP%20SDK-059669?style=flat-square)](https://github.com/modelcontextprotocol/python-sdk)
[![OpenAI SDK](https://img.shields.io/badge/LLM-OpenAI%20SDK-111827?style=flat-square)](https://github.com/openai/openai-python)
[![Tests](https://img.shields.io/badge/pytest-7%2F7%20passing-16A34A?style=flat-square)](tests/test_agent.py)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?style=flat-square)](pyproject.toml)

[在线评测大屏](https://jingziccc.github.io/paper-verify/) · [SciFact 实测报告](docs/benchmark_scifact_90.md) · [SCITAB 实测报告](docs/benchmark_scitab_150.md) · [TAT-QA 泛化报告](docs/benchmark_tatqa_200.md) · [技术说明](docs/engineering.md)

</div>

---

面向科研文献与学术论文实验表的可核验问答与主张核验 Agent。参考开源科研 Agent **[PaperQA2](https://github.com/Future-House/paper-qa)** 的证据相关性评分（RCS）与强引用约束范式，基于 **LangGraph + OpenAI SDK + 官方 MCP SDK** 构建 **「外层 Plan-and-Execute 并发拆解 + 内层 Reflection 五态核验」** 双层架构，针对普通 RAG 读论文时常见的**切碎实验表、漏判反驳主张、偷换指标口径、编造引用与口算算错**五大痛点，提供表文双层混合检索、双层事实隔离 Memory 与 Python AST 安全算术沙箱。

![PaperVerify 架构与痛点对照总览](assets/architecture.png)

---

## 开源顶会数据集实测（Live 三组消融对照）

![PaperVerify 三大权威公开数据集三组消融对比图](assets/benchmark_chart.png)

| 公开权威基准 | 场景与规模 | Naive RAG<br/>(固定切块) | Table-RAG<br/>(表文混合) | **PaperVerify**<br/>(完整 Agent) | 净提升 | 关键机制亮点 |
|---|---|---:|---:|---:|---:|---|
| **[EMNLP 2020 SciFact](docs/benchmark_scifact_90.md)** | 300 篇论文开放检索 · 90 题（无文档提示） | 61.1% (55/90) | 65.6% (59/90) | **91.1% (82/90)** | **+30.0 pt** | 反驳 `30% → 83.3%` · 引用缺失 **`5 → 0`** · 漏召回 `7 → 1` |
| **[EMNLP 2023 SCITAB](docs/benchmark_scitab_150.md)** | 99 篇 arXiv 论文实验表 · 150 题复杂推理 | 43.3% (65/150) | 56.0% (84/150) | **64.0% (96/150)** | **+20.7 pt** | 反驳 **`6% → 62.0%`** · 平均仅 **`1.00`** 次调用 |
| **[ACL 2021 TAT-QA](docs/benchmark_tatqa_200.md)** | 80 篇企业年报 · 200 题跨领域表格泛化 | 51.0% (102/200) | 73.5% (147/200) | **94.0% (188/200)** | **+43.0 pt** | 单位冲突 `49/50` · 未披露拒答 **`50/50`** · 陷阱拦截 **`99/100`** |

---

## 为什么选 PaperVerify？（典型核验场景对照）

| 科研核验场景 | 普通 RAG 常见失效 | PaperVerify 处理结果 |
|---|---|---|
| **开放语料科研主张核验**（SciFact） | 漏检目标论文、编造假引用，或将反驳证据误判为支持 | `MATCH / CONFLICT / UNSUPPORTED` · **PaperQA2 RCS（0–10）** 低分拒答 + 强引用清洗（引用缺失 `5 → 0`） |
| **实验表跨行算术对比**（VSTAR） | 固定切块撕裂表头，或大模型心算小数差值出错 | `MATCH` · 整表召回并交 **Python AST 白名单沙箱**精确计算（`68.06 - 61.78 = 6.28`） |
| **指标与单位口径冲突**（DocVQA） | 原文指标为 `ANLS`，提问按 `Accuracy` 追问仍顺从硬答 | `CONFLICT` · 明确纠偏原文实际指标 `ANLS (32.38)`，代码层硬拦截计算（`SCOPE_CONFLICT_BLOCKED`） |
| **多轮追问防跨论文污染** | 历史聊天塞满窗口，或把上一篇论文数字串到新对话 | **双层 Memory**：超 2 轮滑动工作记忆压缩 + SQLite 长期偏好记忆与论文数值**物理隔离** |

---

## 7 模块极简源码结构

| 模块 | 行数 | 核心职责与采用技术 |
|---|---:|---|
| [`src/agent.py`](src/agent.py) | 635 | 官方 **LangGraph**（`StateGraph` + `MemorySaver` + `graph.stream()`）**Plan-and-Execute** 并发任务拆解 + 内层 **Reflection** 五态审计、`<1ms` 快速路由、PaperQA2 RCS & 强引用清洗、Jaccard 防死循环、滑动工作记忆与官方 **OpenAI SDK** |
| [`src/retrieval.py`](src/retrieval.py) | 395 | **PyMuPDF** 常规表 + 学术三线表解析、表文双层索引（自然语言表卡 + 完整原表）、双语 **BM25 + TF-IDF/向量 RRF**、文档路由及带表格保底的 Cross-Encoder Rerank |
| [`src/tools.py`](src/tools.py) | 73 | **Python AST 白名单安全算术沙箱**（阻断注入与超大幂次 DoS），口径冲突硬拦截 `SCOPE_CONFLICT_BLOCKED` |
| [`src/mcp_server.py`](src/mcp_server.py) | 51 | 官方 **MCP Python SDK**（`@mcp.tool()`，兼容 v2 `MCPServer` / v1 `FastMCP`），`stdio` 暴露 4 项标准工具 |
| [`src/schemas.py`](src/schemas.py) | 112 | **Pydantic v2** 五态强类型契约（`VerificationDecision`、`FinalResponse`）与 LangGraph `AgentState` |
| [`src/server.py`](src/server.py) | 463 | **FastAPI + SQLite** 后端：PDF 上传热入库、`/api/chat/stream` SSE 实时思考流、事实隔离偏好记忆与离线大屏导出 |
| [`src/evaluator.py`](src/evaluator.py) | 297 | 8 并发三组消融评测器、确定性严格判分（状态 + 数值容差 + 引用）与自动化错题归因 |

---

## 实机交互台与评测大屏预览

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/app_chat.png" alt="PaperVerify 实时核验对话台" /><br/>
      <sub><b>实时核验对话台</b>：PDF 上传热入库 · LangGraph SSE 思考流 · AST 验算 · 原文出处</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/app_eval.png" alt="PaperVerify 三组消融评测大屏" /><br/>
      <sub><b>三组消融评测大屏</b>：分题型通过率对比 · 失败根因归因 · 逐题轨迹回放</sub>
    </td>
  </tr>
</table>

---

## 快速启动与一键复现评测

```bash
git clone https://github.com/jingziccc/paper-verify.git && cd paper-verify
pip install -r requirements.txt
pytest -v                                  # 6 项核心回归单测（含 RCS 拒答与编造引用清洗，无需 API Key）

cp .env.example .env                       # 配置 LLM（及可选 Embedding / Rerank）API Key
python3 cli.py serve --port 8765           # 启动 Web 交互台（http://127.0.0.1:8765，加 --mock 可离线体验）
python3 cli.py mcp                         # 以官方 MCP SDK (stdio) 模式启动，可直接接入 Cursor / Claude

# 一键下载顶会开源科研数据集并复现三组对照评测
python3 scripts/prepare_scifact.py && python3 cli.py eval --dataset scifact --workers 8
python3 scripts/prepare_scitab.py  && python3 cli.py eval --dataset scitab  --workers 8
```
