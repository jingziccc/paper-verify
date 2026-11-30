# PaperVerify 评测报告（scifact）

| 实验组 | 总体通过 | 陷阱/反驳/拒答 | 分题型明细 | 平均调用 | 平均 Token | P95(ms) |
|---|---:|---:|---|---:|---:|---:|
| `naive_rag` | 55/90 (61.1%) | 37/60 (61.7%) | not_enough_info:28/30 · refutes:9/30 · supports:18/30 | 1.0 | 558.5 | 1603.7 |
| `table_rag` | 59/90 (65.6%) | 35/60 (58.3%) | not_enough_info:29/30 · refutes:6/30 · supports:24/30 | 1.0 | 2950.5 | 1882.1 |
| `verify_agent` | 82/90 (91.1%) | 54/60 (90.0%) | not_enough_info:29/30 · refutes:25/30 · supports:28/30 | 2.0 | 4140.4 | 6258.0 |

## 失败根因归因
- `naive_rag`: CITATION_MISS=5, CONFLICT_OR_REFUSAL_MISSED=23, RETRIEVAL_MISS=7
- `table_rag`: CITATION_MISS=4, CONFLICT_OR_REFUSAL_MISSED=23, RETRIEVAL_MISS=4
- `verify_agent`: CONFLICT_OR_REFUSAL_MISSED=7, RETRIEVAL_MISS=1
