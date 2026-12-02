#!/usr/bin/env python3
"""PaperVerify 统一命令行入口：serve / ask / eval / report / mcp / ping。"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.agent import PROJECT_ROOT, PaperVerifyAgent
from src.evaluator import load_eval_cases, render_report, run_benchmark
from src.mcp_server import create_mcp_server
from src.server import export_static_dashboard, start_server


def main() -> int:
    parser = argparse.ArgumentParser(description="PaperVerify CLI (LangGraph + OpenAI SDK + MCP)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ping", help="测试 .env 中配置的 LLM 连通性")

    p_ask = sub.add_parser("ask", help="单题文档核验问答")
    p_ask.add_argument("question")
    p_ask.add_argument(
        "--pipeline", choices=["naive_rag", "table_rag", "verify_agent"], default="verify_agent"
    )
    p_ask.add_argument("--mock", action="store_true")

    p_eval = sub.add_parser("eval", help="运行三组并发对照评测")
    p_eval.add_argument(
        "--dataset", choices=["scitab", "scifact", "holdout", "dev", "tatqa"], default="scitab"
    )
    p_eval.add_argument("--workers", type=int, default=6)
    p_eval.add_argument("--limit", type=int, default=0)
    p_eval.add_argument("--mock", action="store_true")

    p_rep = sub.add_parser("report", help="从最新评测 JSONL 导出离线 HTML 大屏")
    p_rep.add_argument("--trace", default="")

    p_srv = sub.add_parser("serve", help="启动本地 Web 交互台（FastAPI + SSE）")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--mock", action="store_true")

    p_mcp = sub.add_parser("mcp", help="启动官方 MCP Server (stdio)")
    p_mcp.add_argument("--mock", action="store_true")

    args = parser.parse_args()

    if args.cmd == "ping":
        agent = PaperVerifyAgent()
        reply, _, ms = agent._chat("Be concise.", "Reply OK only.")
        print(f"OK | model={agent.model} | latency={ms}ms | reply={reply.strip()[:30]}")
        return 0

    if args.cmd == "ask":
        resp = PaperVerifyAgent(use_mock=args.mock).run(args.question, pipeline=args.pipeline)
        print(
            f"[{resp.status}] {resp.answer}\n出处: {resp.citations} | 调用: {resp.llm_calls} | 耗时: {resp.latency_ms}ms"
        )
        return 0

    if args.cmd == "eval":
        data_map = {
            "scitab": (
                PROJECT_ROOT / "data/eval/scitab_eval.jsonl",
                PROJECT_ROOT / "data/scitab_corpus",
            ),
            "scifact": (
                PROJECT_ROOT / "data/eval/scifact_eval.jsonl",
                PROJECT_ROOT / "data/scifact_corpus",
            ),
            "dev": (PROJECT_ROOT / "data/eval/dev_phf_crop.jsonl", PROJECT_ROOT / "data/corpus"),
            "holdout": (
                PROJECT_ROOT / "data/eval/holdout_eval.jsonl",
                PROJECT_ROOT / "data/corpus",
            ),
            "tatqa": (
                PROJECT_ROOT / "data/eval/tatqa_eval.jsonl",
                PROJECT_ROOT / "data/tatqa_corpus",
            ),
        }
        eval_file, corpus_dir = data_map[args.dataset]
        cases = load_eval_cases(eval_file)
        if args.limit > 0:
            cases = cases[: args.limit]
        agent = PaperVerifyAgent(corpus_dir=corpus_dir, use_mock=args.mock)
        summaries, _, report_path = run_benchmark(
            agent,
            cases,
            output_dir=PROJECT_ROOT / "outputs",
            dataset_name=args.dataset,
            workers=args.workers,
        )
        print(render_report(args.dataset, summaries))
        if report_path:
            print(f"报告已保存: {report_path}")
        return 0

    if args.cmd == "report":
        out = export_static_dashboard(
            PROJECT_ROOT / "data/corpus",
            PROJECT_ROOT / "outputs",
            Path(args.trace) if args.trace else None,
        )
        print(f"评测大屏已生成: {out}")
        return 0

    if args.cmd == "serve":
        start_server(host=args.host, port=args.port, use_mock=args.mock)
        return 0

    if args.cmd == "mcp":
        mcp = create_mcp_server(PaperVerifyAgent(use_mock=args.mock))
        mcp.run(transport="stdio")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
