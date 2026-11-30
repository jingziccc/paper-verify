# PaperVerify Agent 离线对照评测报告（tatqa | mode=live）

> 说明：`mode=mock` 仅用于离线代码链路自检，不可作为简历实测数据；正式对照结果请使用 `--live` 调用同济本地或真实大模型 API 后生成。

## 1. 三组对照核心指标总表

| 实验组 | 总体严格通过 | 陷阱拦截（冲突/拒答/模糊） | 计算题通过 | 文档召回 | 平均调用 | 平均补查 | 平均 Token | P95 延迟(ms) | 降级/熔断数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 102/200 (51.0%) | 43/100 (43.0%) | 24/50 | 200/200 | 0.99 | 0.0 | 1861.6 | 50122.2 | 2/0 |
| `table_rag` | 147/200 (73.5%) | 57/100 (57.0%) | 40/50 | 200/200 | 1.0 | 0.0 | 1121.8 | 7744.0 | 0/0 |
| `verify_agent` | 188/200 (94.0%) | 99/100 (99.0%) | 39/50 | 200/200 | 1.0 | 0.0 | 2741.6 | 19460.3 | 0/0 |

## 2. 分题型通过情况与失败归因

### `naive_rag`
- 分题型：{"calculation": "24/50", "conflict": "16/50", "direct_read": "35/50", "unsupported": "27/50"}
- 失败归因：{"CALC_OR_NUMERIC_ERROR": 35, "CITATION_MISS": 7, "CONFLICT_OR_REFUSAL_MISSED": 53, "RUNTIME_DEGRADED": 2, "KEYWORD_OR_SCOPE_GAP": 1}
- 代表性失败样例（最多 3 条）：
  - `tatqa_eval_span_003` (direct_read) → `CALC_OR_NUMERIC_ERROR` | status=MATCH | flags=[] | ans=无法确定。检索片段 `tatqa_002_53474060::naive_001` 只包含表题“Net sales by segment and industry end mark
  - `tatqa_eval_span_011` (direct_read) → `CALC_OR_NUMERIC_ERROR` | status=MATCH | flags=[] | ans=FY19 has the higher EBITDA: **$85.1 million in FY19** vs. **$62.6 million in FY18** (sourc
  - `tatqa_eval_span_013` (direct_read) → `CALC_OR_NUMERIC_ERROR` | status=MATCH | flags=[] | ans=无法确定。检索到的 `tatqa_013_1c9e6c58` 片段仅包含表题（Company balance sheet），未包含 “Investments” 在各年度的具体金额，

### `table_rag`
- 分题型：{"calculation": "40/50", "conflict": "23/50", "direct_read": "50/50", "unsupported": "34/50"}
- 失败归因：{"CALC_OR_NUMERIC_ERROR": 10, "CONFLICT_OR_REFUSAL_MISSED": 39, "KEYWORD_OR_SCOPE_GAP": 4}
- 代表性失败样例（最多 3 条）：
  - `tatqa_eval_arith_008` (calculation) → `CALC_OR_NUMERIC_ERROR` | status=MATCH | flags=[] | ans=The 2019 defined contribution schemes amount is **€166 million** (table row “Defined contr
  - `tatqa_eval_arith_009` (calculation) → `CALC_OR_NUMERIC_ERROR` | status=MATCH | flags=[] | ans=The 2019 defined benefit schemes amount was **€57 million** (2019 €m column, “Defined bene
  - `tatqa_eval_arith_010` (calculation) → `CALC_OR_NUMERIC_ERROR` | status=MATCH | flags=[] | ans=The 2019 defined contribution schemes amount was **€166 million**, and the 2019 defined be

### `verify_agent`
- 分题型：{"calculation": "39/50", "conflict": "49/50", "direct_read": "50/50", "unsupported": "50/50"}
- 失败归因：{"CALC_OR_NUMERIC_ERROR": 8, "CONFLICT_OR_REFUSAL_MISSED": 4}
- 代表性失败样例（最多 3 条）：
  - `tatqa_eval_arith_008` (calculation) → `CALC_OR_NUMERIC_ERROR` | status=MATCH | flags=[] | ans=2019 年 Defined contribution schemes 为 166 €m，即 166 million 欧元。
  - `tatqa_eval_arith_009` (calculation) → `CALC_OR_NUMERIC_ERROR` | status=MATCH | flags=[] | ans=2019 年 Defined benefit schemes 为 57 €m，即 57 million（欧元百万）。
  - `tatqa_eval_arith_010` (calculation) → `CALC_OR_NUMERIC_ERROR` | status=MATCH | flags=[] | ans=2019 年 Defined contribution schemes 为 166 €m，Defined benefit schemes 为 57 €m，二者差额为 109 €m，
