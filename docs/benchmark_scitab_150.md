# PaperVerify 评测报告（scitab）

| 实验组 | 总体通过 | 陷阱/反驳/拒答 | 分题型明细 | 平均调用 | 平均 Token | P95(ms) |
|---|---:|---:|---|---:|---:|---:|
| `naive_rag` | 65/150 (43.3%) | 48/100 (48.0%) | not_enough_info:45/50 · refutes:3/50 · supports:17/50 | 1.0 | 905.0 | 1685.5 |
| `table_rag` | 84/150 (56.0%) | 43/100 (43.0%) | not_enough_info:32/50 · refutes:11/50 · supports:41/50 | 1.0 | 757.4 | 2081.4 |
| `verify_agent` | 96/150 (64.0%) | 67/100 (67.0%) | not_enough_info:36/50 · refutes:31/50 · supports:29/50 | 1.0 | 2042.2 | 5238.5 |

## 失败根因归因
- `naive_rag`: CONFLICT_OR_REFUSAL_MISSED=58, RETRIEVAL_MISS=27
- `table_rag`: CONFLICT_OR_REFUSAL_MISSED=66
- `verify_agent`: CONFLICT_OR_REFUSAL_MISSED=54
