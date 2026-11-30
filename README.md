# PaperVerify

面向科研文献与学术论文实验表的可核验问答与主张核验 Agent。吸收并改进开源科研文献 Agent **[PaperQA2](https://github.com/Future-House/paper-qa)** 的 Evidence-First / RCS 相关性评分与强引用约束范式，基于 **LangGraph + OpenAI SDK + 官方 MCP SDK**，针对普通 RAG 在科研文献核验中常见的**切碎实验表、反驳主张漏判、偷换指标口径、编造引用与口算算错**问题，构建表文双层混合检索、五态口径审计与 Python AST 安全算术沙箱。

[在线评测大屏](https://jingziccc.github.io/paper-verify/) · [SciFact 实测报告](docs/benchmark_scifact_90.md) · [SCITAB 实测报告](docs/benchmark_scitab_150.md) · [技术说明](docs/engineering.md) · [评测口径](docs/evaluation.md)

![PaperVerify 架构与痛点对照总览](assets/architecture.png)

---

## 典型科研文献核验示例

| 科研核验场景 | 普通 RAG 常见失效 | PaperVerify 处理结果 |
|---|---|---|
| **开放语料科研主张核验**（SciFact） | 漏检目标论文、编造引用编号，或把反驳证据误判为支持 | `MATCH` / `CONFLICT` / `UNSUPPORTED` · RCS 相关性评分 + 强引用清洗（引用遗漏 `5 → 0`） |
| **论文实验表跨行计算**：PHF-Crop 在 LLaVA-1.5-7B 的 VSTAR 上较最强 ViCrop 提升多少？ | 固定切块切碎表头，或大模型口算小数差值出错 | `MATCH` · 整表召回并交 Python AST 白名单沙箱精确验算（`68.06 - 61.78 = 6.28`） |
| **指标口径冲突**：DocVQA 原文指标为 `ANLS`，提问要求按 `Accuracy` 报告 | 顺从错误前提直接套用表内 `32.38` 回答 | `CONFLICT` · 纠偏原文为 `ANLS`，代码层硬拦截错误算术（`SCOPE_CONFLICT_BLOCKED`） |
| **原文未披露拒答**：追问论文未测的推理延迟毫秒或实验表未覆盖的指标 | 凭先验常识或相近数字硬编 | `UNSUPPORTED` · 保守拒答并说明原文实际实验范围 |

![PaperVerify 实机对话核验台（PDF 上传 · 实时思考 · AST 验算 · 原文出处）](assets/app_chat.png)

---

## 核心架构与相对 PaperQA2 的改进（7 模块极简实现）

- **PaperQA2 范式吸收 + LangGraph 状态图编排**（[`src/agent.py`](src/agent.py) · [`src/schemas.py`](src/schemas.py)）：保留 PaperQA2 的证据相关性评分（RCS `0–10`，低相关 `≤2` 自动阻断 `MATCH`）与强引用校验（代码层清除任何未在召回上下文中出现的编造 `chunk_id`）；使用官方 `langgraph.graph.StateGraph` + `MemorySaver` 编排 `parse → retrieve → verify → (rewrite | calc | END)`，显式论文单轮 `<1ms` 快速路由，内置补查上限（`rewrites < 2`）与 Jaccard 去重，支持 `graph.stream()` 实时推送思考节点。
- **PDF 三线表解析与表文双层混合检索**（[`src/retrieval.py`](src/retrieval.py)）：弥补 PaperQA2 对 Markdown 表格易碎的短板；PyMuPDF 解析常规表与学术三线表，整表不拆散（自然语言表卡送检索、完整原表留审计），融合双语 BM25 + 向量/TF-IDF RRF、文档元数据路由及可选 Cross-Encoder 重排。
- **官方 MCP Server 与 Python AST 算术沙箱**（[`src/mcp_server.py`](src/mcp_server.py) · [`src/tools.py`](src/tools.py)）：基于官方 `mcp` Python SDK（`@mcp.tool()`）以 `stdio` 暴露 `list_documents / hybrid_search / python_calc / verify_claim` 四项标准工具；AST 白名单沙箱杜绝代码注入与超大幂次 DoS，并在口径冲突时强拦截计算。
- **FastAPI + SQLite 交互与多基准并发评测**（[`src/server.py`](src/server.py) · [`src/evaluator.py`](src/evaluator.py) · [`cli.py`](cli.py)）：支持 PDF 上传热建索引、SSE 实时思考流、超 2 轮滑动工作记忆压缩 + SQLite 事实隔离偏好记忆，以及 8 并发三组对照评测与离线大屏导出。

---

## 开源科研数据集实测指标（DeepSeek API 真实三组消融）

### 1. EMNLP 2020 **SciFact**（AllenAI 开放语料科研主张核验 · 300 篇论文 / 90 题均衡无文档提示）

| 实验组 | 总体严格通过 | 反驳 + 拒答 | Supports (30) | Refutes (30) | NEI (30) | 检索漏召回 | 引用缺失 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Naive RAG**（固定切块 + 单路检索） | 55/90 (**61.1%**) | 37/60 (61.7%) | 18/30 | 9/30 | 28/30 | 7 | 5 |
| **Table-RAG**（结构化切分 + 混合 RRF） | 59/90 (**65.6%**) | 35/60 (58.3%) | 24/30 | 6/30 | 29/30 | 4 | 4 |
| **PaperVerify Agent**（LangGraph + RCS + 强引用） | **82/90 (91.1%)** | **54/60 (90.0%)** | **28/30** | **25/30** | **29/30** | **1** | **0** |

### 2. EMNLP 2023 **SCITAB**（arXiv 论文实验表复杂推理核验 · 99 篇论文表 / 150 题均衡）

| 实验组 | 总体严格通过 | 反驳 + 拒答 | Supports (50) | Refutes (50) | NEI (50) | 平均调用 |
|---|---:|---:|---:|---:|---:|---:|
| **Naive RAG** | 65/150 (**43.3%**) | 48/100 (48.0%) | 17/50 | 3/50 | 45/50 | 1.0 |
| **Table-RAG** | 84/150 (**56.0%**) | 43/100 (43.0%) | **41/50** | 11/50 | 32/50 | 1.0 |
| **PaperVerify Agent** | **96/150 (64.0%)** | **67/100 (67.0%)** | 29/50 | **31/50** | 36/50 | **1.0** |

> 另在跨领域表格基准 **ACL 2021 TAT-QA**（80 篇年报 / 200 题）上完成泛化验证：总体通过率 **51.0% → 73.5% → 94.0%**，陷阱拦截 **99/100**（详见 [benchmark_tatqa_200.md](docs/benchmark_tatqa_200.md)）。

![PaperVerify 评测对照大屏预览](assets/app_eval.png)

---

## 快速启动与数据集一键复现

```bash
git clone https://github.com/jingziccc/paper-verify.git && cd paper-verify
pip install -r requirements.txt
pytest -v                                  # 6 项核心回归单测（含 RCS 拒答与编造引用清洗，无需 API Key）

cp .env.example .env                       # 配置 LLM（及可选 Embedding / Rerank）API Key
python3 cli.py serve --port 8765           # 启动 Web 交互台（http://127.0.0.1:8765，加 --mock 可离线体验）
python3 cli.py mcp                         # 以官方 MCP SDK (stdio) 模式启动

# 一键下载开源科研数据集并复现三组对照评测
python3 scripts/prepare_scifact.py && python3 cli.py eval --dataset scifact --workers 8
python3 scripts/prepare_scitab.py  && python3 cli.py eval --dataset scitab  --workers 8
```
