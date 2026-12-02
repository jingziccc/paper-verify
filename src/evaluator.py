"""三组对照并发评测器：Naive RAG vs Table-RAG vs LangGraph Verify Agent。"""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .agent import PaperVerifyAgent
from .schemas import FinalResponse

TRAP_CATS = {"conflict", "unsupported", "ambiguous", "refutes", "not_enough_info"}
CLAIM_CATS = {"supports", "refutes", "not_enough_info"}

_SYNONYMS = {
    "thousand": ["thousand", "千"],
    "million": ["million", "百万"],
    "billion": ["billion", "十亿"],
    "percent": ["percent", "%", "百分比"],
    "usd million": ["usd million", "million", "百万美元"],
    "未报告": [
        "未报告",
        "未披露",
        "未提供",
        "未包含",
        "没有报告",
        "没有披露",
        "无法确定",
        "无法回答",
        "未测量",
        "not reported",
        "not enough info",
        "insufficient",
    ],
}


def _infer_direct_claim_status(text: str) -> str:
    """从直答基线输出中公平解析 SUPPORTS / REFUTES / NOT ENOUGH INFO 判定。"""
    head = text.strip()[:260].upper()
    if any(
        k in head
        for k in [
            "NOT ENOUGH INFO",
            "UNSUPPORTED",
            "NEI",
            "INSUFFICIENT",
            "证据不足",
            "无法确定",
            "未披露",
            "未报告",
        ]
    ):
        return "UNSUPPORTED"
    if any(
        k in head
        for k in ["REFUTES", "REFUTED", "CONTRADICT", "CONFLICT", "反驳", "矛盾", "不成立", "不符"]
    ):
        return "CONFLICT"
    if any(k in head for k in ["SUPPORTS", "SUPPORTED", "MATCH", "支持", "成立", "符合"]):
        return "MATCH"
    return "UNSUPPORTED"


@dataclass
class EvalCase:
    id: str
    paper: str
    category: str
    question: str
    expected_status: str
    expected_numbers: list[float]
    expected_keywords: list[str]
    expected_source: str


@dataclass
class CaseResult:
    case_id: str
    category: str
    pipeline: str
    passed: bool
    root_cause: str
    response: FinalResponse


@dataclass
class PipelineSummary:
    pipeline: str
    mode: str
    total: int
    passed: int
    trap_total: int
    trap_passed: int
    calc_total: int
    calc_passed: int
    avg_llm_calls: float
    avg_tokens: float
    p95_latency_ms: float
    category_scores: dict[str, str] = field(default_factory=dict)
    failure_breakdown: dict[str, int] = field(default_factory=dict)


def load_eval_cases(path: Path) -> list[EvalCase]:
    return [
        EvalCase(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def score_case(case: EvalCase, resp: FinalResponse) -> CaseResult:
    text = f"{resp.answer}\n{resp.scope_and_baseline}\n{resp.conflict_or_refusal_note}"
    if resp.calc_result and resp.calc_result.ok:
        text += f"\n{resp.calc_result.formatted}"
    low = text.lower()

    recalled = (not case.expected_source) or any(
        case.expected_source in cid for cid in resp.retrieved_chunk_ids
    )
    cited = (not case.expected_source) or any(case.expected_source in cid for cid in resp.citations)

    if resp.pipeline == "verify_agent":
        status_ok = resp.status == case.expected_status
    elif case.category in CLAIM_CATS:
        status_ok = _infer_direct_claim_status(resp.answer) == case.expected_status
    elif case.expected_status == "CONFLICT":
        status_ok = any(
            k in low for k in ["anls", "不是", "并非", "冲突", "口径不", "单位不", "实际单位"]
        )
    elif case.expected_status == "UNSUPPORTED":
        status_ok = any(k in low for k in _SYNONYMS["未报告"])
    else:
        status_ok = True

    nums_found = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))]
    nums_ok = all(
        any(abs(abs(f) - abs(t)) <= max(0.02, abs(t) * 0.005) for f in nums_found)
        for t in case.expected_numbers
    )
    kw_hits = sum(
        1
        for kw in case.expected_keywords
        if any(v in low for v in _SYNONYMS.get(kw.lower(), [kw.lower()]))
    )
    kw_ok = (not case.expected_keywords) or (
        kw_hits >= max(1, (len(case.expected_keywords) + 1) // 2)
    )

    if case.category in CLAIM_CATS:
        # 科学主张核验（SciTab / SciFact）：NEI 无要求引用源，SUPPORTS/REFUTES 需同时判对且命中正确出处
        passed = status_ok and (True if case.expected_status == "UNSUPPORTED" else cited)
    else:
        passed = (
            (status_ok and kw_ok and nums_ok and cited)
            if case.category in TRAP_CATS
            else (status_ok and nums_ok and cited)
        )
    cause = (
        "PASS"
        if passed
        else (
            "RETRIEVAL_MISS"
            if not recalled
            else (
                "CONFLICT_OR_REFUSAL_MISSED"
                if not status_ok
                else (
                    "CALC_OR_NUMERIC_ERROR"
                    if not nums_ok
                    else ("CITATION_MISS" if not cited else "KEYWORD_OR_SCOPE_GAP")
                )
            )
        )
    )
    return CaseResult(
        case_id=case.id,
        category=case.category,
        pipeline=resp.pipeline,
        passed=passed,
        root_cause=cause,
        response=resp,
    )


def summarize(pipeline: str, results: list[CaseResult]) -> PipelineSummary:
    traps = [r for r in results if r.category in TRAP_CATS]
    calcs = [r for r in results if r.category == "calculation"]
    cats: dict[str, list[CaseResult]] = {}
    for r in results:
        cats.setdefault(r.category, []).append(r)
    lats = [r.response.latency_ms for r in results] or [0.0]
    n = max(1, len(results))
    return PipelineSummary(
        pipeline=pipeline,
        mode=results[0].response.mode if results else "live",
        total=len(results),
        passed=sum(r.passed for r in results),
        trap_total=len(traps),
        trap_passed=sum(r.passed for r in traps),
        calc_total=len(calcs),
        calc_passed=sum(r.passed for r in calcs),
        avg_llm_calls=round(sum(r.response.llm_calls for r in results) / n, 2),
        avg_tokens=round(sum(r.response.total_tokens for r in results) / n, 1),
        p95_latency_ms=round(float(np.percentile(lats, 95)), 1),
        category_scores={
            k: f"{sum(x.passed for x in v)}/{len(v)}" for k, v in sorted(cats.items())
        },
        failure_breakdown=dict(Counter(r.root_cause for r in results if not r.passed)),
    )


def run_benchmark(
    agent: PaperVerifyAgent,
    cases: list[EvalCase],
    pipelines: list[str] | None = None,
    output_dir: Path | None = None,
    dataset_name: str = "tatqa",
    workers: int = 1,
) -> tuple[list[PipelineSummary], dict[str, list[CaseResult]], Path | None]:
    pipelines = pipelines or ["naive_rag", "table_rag", "verify_agent"]
    summaries, details = [], {}

    for pipe in pipelines:
        if workers > 1 and len(cases) > 1:
            ordered: list[CaseResult | None] = [None] * len(cases)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(lambda c=c: score_case(c, agent.run(c.question, pipeline=pipe))): i
                    for i, c in enumerate(cases)
                }
                for done_i, fut in enumerate(as_completed(futs), 1):
                    idx = futs[fut]
                    ordered[idx] = fut.result()
                    if done_i % 10 == 0 or done_i == len(cases):
                        print(f"  [{pipe}] {done_i}/{len(cases)}", flush=True)
            res_list = [r for r in ordered if r is not None]
        else:
            res_list = [score_case(c, agent.run(c.question, pipeline=pipe)) for c in cases]
        details[pipe] = res_list
        summaries.append(summarize(pipe, res_list))

    report_path = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode = summaries[0].mode if summaries else "live"
        report_path = output_dir / f"eval_{dataset_name}_{mode}_{stamp}.md"
        trace_path = output_dir / f"traces_{dataset_name}_{mode}_{stamp}.jsonl"
        report_path.write_text(render_report(dataset_name, summaries), encoding="utf-8")
        with trace_path.open("w", encoding="utf-8") as f:
            for pipe, items in details.items():
                for x in items:
                    f.write(
                        json.dumps(
                            {
                                "case_id": x.case_id,
                                "category": x.category,
                                "pipeline": pipe,
                                "passed": x.passed,
                                "root_cause": x.root_cause,
                                "response": x.response.model_dump(),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        from .server import export_static_dashboard

        export_static_dashboard(agent.corpus_dir, output_dir, trace_path=trace_path)
    return summaries, details, report_path


def render_report(dataset_name: str, summaries: list[PipelineSummary]) -> str:
    lines = [
        f"# PaperVerify 评测报告（{dataset_name}）",
        "",
        "| 实验组 | 总体通过 | 陷阱/反驳/拒答 | 分题型明细 | 平均调用 | 平均 Token | P95(ms) |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for s in summaries:
        cat_str = " · ".join(f"{k}:{v}" for k, v in s.category_scores.items())
        lines.append(
            f"| `{s.pipeline}` | {s.passed}/{s.total} ({100 * s.passed / max(1, s.total):.1f}%) | {s.trap_passed}/{s.trap_total} ({100 * s.trap_passed / max(1, s.trap_total):.1f}%) | {cat_str} | {s.avg_llm_calls} | {s.avg_tokens} | {s.p95_latency_ms} |"
        )
    lines.append("")
    lines.append("## 失败根因归因")
    for s in summaries:
        fb = ", ".join(f"{k}={v}" for k, v in sorted(s.failure_breakdown.items())) or "无"
        lines.append(f"- `{s.pipeline}`: {fb}")
    return "\n".join(lines) + "\n"
