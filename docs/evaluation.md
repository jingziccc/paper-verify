# 评测口径与实测结果

本项目全部量化指标均来自公开权威学术基准的**真实大模型三组对照实测（`live`）**，提供一键下载与复现脚本，拒绝手写小样本自嗨评测。

---

## 1. EMNLP 2020 SciFact（开放语料科研主张核验 · 主评测一）

- **来源**：AllenAI [SciFact](https://github.com/allenai/scifact)，自动复现脚本 [scripts/prepare_scifact.py](../scripts/prepare_scifact.py)。
- **构建方式**：从 `claims_dev.jsonl` 均衡抽取 **90 条科研主张**（`SUPPORT / CONTRADICT / NEI` 各 30 条，`seed=42`），混合目标文献与随机干扰文献构成 **300 篇真实科研论文摘要开放语料库**；**提问中不给任何文档 ID 提示**，同时检验开放检索、反驳识别、NEI 保守拒答与出处忠实度。
- **实测结果**（DeepSeek API `deepseek-chat`，8 并发，报告见 [benchmark_scifact_90.md](benchmark_scifact_90.md)）：

| 管线 | 总体严格通过 | 反驳 + 拒答 | Supports (30) | Refutes (30) | NEI (30) | 检索漏召回 | 引用缺失 | 平均调用 | P95 延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 55/90 (61.1%) | 37/60 (61.7%) | 18/30 | 9/30 | 28/30 | 7 | 5 | 1.0 | 1.60s |
| `table_rag` | 59/90 (65.6%) | 35/60 (58.3%) | 24/30 | 6/30 | 29/30 | 4 | 4 | 1.0 | 1.88s |
| `verify_agent` | **82/90 (91.1%)** | **54/60 (90.0%)** | **28/30** | **25/30** | **29/30** | **1** | **0** | 2.0 | 6.26s |

- **核心归因**：`verify_agent` 通过约束关键词抽取 + 混合 RRF 把检索漏召回从 `7 → 1`；通过 PaperQA2 风格强引用清洗将 `CITATION_MISS` 从 `5 → 0`；通过显式五态审计把科研反驳主张（`REFUTES`）识别率从 `20.0% / 30.0%` 拉升至 **83.3%（25/30）**。

---

## 2. EMNLP 2023 SCITAB（arXiv 论文实验表复杂核验 · 主评测二）

- **来源**：[XinyuanLu00/SciTab](https://github.com/XinyuanLu00/SciTab)，自动复现脚本 [scripts/prepare_scitab.py](../scripts/prepare_scitab.py)。
- **构建方式**：从官方 `sci_tab.json` 清洗残缺碎片后均衡抽取 **150 条科研表格主张**（`supports / refutes / not enough info` 各 50 条，`seed=42`），覆盖 **99 篇真实 arXiv CS/ML/NLP 论文实验表**，检验整表检索、多行数值对比与反驳拦截能力。
- **实测结果**（DeepSeek API `deepseek-chat`，8 并发，报告见 [benchmark_scitab_150.md](benchmark_scitab_150.md)）：

| 管线 | 总体严格通过 | 反驳 + 拒答 | Supports (50) | Refutes (50) | NEI (50) | 平均调用 | P95 延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 65/150 (43.3%) | 48/100 (48.0%) | 17/50 | 3/50 | 45/50 | 1.0 | 1.69s |
| `table_rag` | 84/150 (56.0%) | 43/100 (43.0%) | **41/50** | 11/50 | 32/50 | 1.0 | 2.08s |
| `verify_agent` | **96/150 (64.0%)** | **67/100 (67.0%)** | 29/50 | **31/50** | 36/50 | **1.0** | 5.24s |

- **核心归因**：`naive_rag` 切碎实验表导致 `REFUTES` 仅 `3/50 (6%)`；`verify_agent` 在保持平均 `1.0` 次调用下将反驳主张识别拉升至 **31/50 (62%)**（较 `table_rag` 提升近 3 倍）。同时暴露了真实研究边界：部分 arXiv 主张依赖孤立表格之外的正文术语解释，导致严格审计在 `supports` 上相对偏保守（`29/50`），后续接入论文正文上下文联合索引可进一步释放召回。

---

## 3. ACL 2021 TAT-QA（跨领域长表格数值与单位陷阱泛化验证）

- 在 80 篇真实企业年报 / 200 题零重叠留出集上完成跨领域泛化实测：总体严格通过率 **51.0% (`naive_rag`) → 73.5% (`table_rag`) → 94.0% (`verify_agent`)**，单位冲突与未披露陷阱拦截率 **99/100**（详见 [benchmark_tatqa_200.md](benchmark_tatqa_200.md)）。
