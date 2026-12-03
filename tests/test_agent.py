"""核心机制回归测试：表文索引、混合检索、AST 沙箱、LangGraph 状态图、官方 MCP 与流式事件。"""

from __future__ import annotations

from pathlib import Path

from src.agent import PaperVerifyAgent, format_working_memory
from src.evaluator import load_eval_cases, run_benchmark
from src.mcp_server import create_mcp_server
from src.retrieval import HybridRetriever, chunk_naive, chunk_table_aware, sanitize_doc_id
from src.server import SQLiteStore
from src.tools import build_docker_sandbox_cmd, safe_python_calc

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"


def test_table_aware_chunking_and_hybrid_retrieval():
    naive = chunk_naive(CORPUS_DIR)
    table_chunks = chunk_table_aware(CORPUS_DIR)
    tables = [c for c in table_chunks if c.chunk_type == "table"]
    assert any(
        t.doc_id == "phf_crop" and "HRBench-4K" in t.content and "Qwen2.5-VL-3B" in t.content
        for t in tables
    )
    assert not any(
        c.doc_id == "phf_crop" and "TextVQA" in c.content and "Qwen2.5-VL-3B" in c.content
        for c in naive
    )

    retriever = HybridRetriever(table_chunks, use_hybrid=True, allow_remote=False)
    hits = retriever.retrieve("LLaVA DocVQA ANLS PHF-Crop", top_k=3)
    assert any(h.chunk.doc_id == "phf_crop" and "32.38" in h.chunk.content for h in hits)


def test_ast_calc_sandbox_accuracy_and_security():
    ok = safe_python_calc("68.06 - 61.78", scope_consistent=True)
    assert ok.ok and ok.formatted == "6.28"

    # 多函数混合计算走独立子进程沙箱
    avg = safe_python_calc("round(sum([51.94, 57.01, 58.37]) / 3, 2)", scope_consistent=True)
    assert avg.ok and avg.formatted == "55.77"

    blocked = safe_python_calc("68.06 - 61.78", scope_consistent=False)
    assert not blocked.ok and blocked.blocked_reason == "SCOPE_CONFLICT_BLOCKED"

    assert not safe_python_calc("10 / 0").ok
    assert not safe_python_calc("__import__('os').system('id')").ok
    assert not safe_python_calc("open('/etc/passwd').read()").ok
    assert not safe_python_calc("10 ** 99999").ok

    # 验证 Docker 隔离容器命令具备断网、只读、去权限与资源限额硬约束
    docker_cmd = build_docker_sandbox_cmd("python:3.12-slim")
    for flag in (
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--memory=128m",
        "--cpus=0.5",
        "--pids-limit=32",
    ):
        assert flag in docker_cmd


def test_langgraph_agent_and_stream_events():
    agent = PaperVerifyAgent(corpus_dir=CORPUS_DIR, use_mock=True)

    # 1) 口径冲突拦截
    r_conf = agent.run("LLaVA-1.5-7B 在 DocVQA 上使用 PHF-Crop 的准确率（Accuracy）是多少？")
    assert r_conf.status == "CONFLICT" and "ANLS" in r_conf.answer

    # 2) AST 精确算术路径
    r_calc = agent.run(
        "PHF-Crop 在 LLaVA-1.5-7B 的 VSTAR 任务上，相比表现最好的 ViCrop 对照提高了多少分？"
    )
    assert (
        r_calc.status == "MATCH" and r_calc.calc_result and r_calc.calc_result.formatted == "6.28"
    )

    # 3) LangGraph stream 实时思考 + 逐字输出事件
    events = list(
        agent.stream("LLaVA-1.5-7B 在 DocVQA 上使用 PHF-Crop 的准确率（Accuracy）是多少？")
    )
    types = [e["type"] for e in events]
    assert "thought" in types and "token" in types and types[-1] == "done"


def test_official_mcp_server_tools():
    agent = PaperVerifyAgent(corpus_dir=CORPUS_DIR, use_mock=True)
    mcp = create_mcp_server(agent)
    # 兼容 mcp v2 MCPServer 与 v1 FastMCP 工具注册检查
    tool_mgr = getattr(mcp, "_tool_manager", None)
    names = set(tool_mgr._tools.keys()) if tool_mgr else set()
    assert {"list_documents", "hybrid_search", "python_calc", "verify_claim"}.issubset(names)


def test_working_memory_sqlite_and_eval_smoke(tmp_path: Path):
    assert sanitize_doc_id("PHF-Crop 论文稿 (v2).pdf") == "PHF-Crop_论文稿_v2"
    hist = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"第 {i} 轮讨论 DocVQA"}
        for i in range(6)
    ]
    wm = format_working_memory(hist, keep_recent=2)
    assert "【早期记忆摘要】" in wm and "【近期对话】" in wm

    store = SQLiteStore(tmp_path / "test.db")
    store.set_memory("输出偏好", "保留原文表号")
    assert "绝不可覆盖原文事实" in store.memory_prompt()
    assert store.delete_memory("输出偏好") is True

    agent = PaperVerifyAgent(corpus_dir=CORPUS_DIR, use_mock=True)
    cases = load_eval_cases(CORPUS_DIR.parent / "eval" / "dev_phf_crop.jsonl")
    summaries, _, report = run_benchmark(agent, cases, output_dir=tmp_path, dataset_name="dev")
    assert len(summaries) == 3 and report and report.exists()


def test_paperqa2_rcs_and_citation_guard():
    """验证 PaperQA2 风格 RCS 低相关性拒答与编造引用自动清洗。"""
    from src.schemas import VerificationDecision

    agent = PaperVerifyAgent(corpus_dir=CORPUS_DIR, use_mock=True)
    orig = agent._chat_schema

    def fake_schema(system, user, schema_cls):
        if schema_cls is VerificationDecision:
            return (
                VerificationDecision(
                    status="MATCH",
                    evidence_relevance_score=1,
                    cited_chunk_ids=["fabricated_paper::fake_chunk_999"],
                    draft_answer="猜测性回答",
                ),
                100,
                5.0,
            )
        return orig(system, user, schema_cls)

    agent._chat_schema = fake_schema  # type: ignore[method-assign]
    resp = agent.run("某篇不存在的量子论文中模型准确率是多少？")
    assert resp.status == "UNSUPPORTED"
    assert "RCS_LOW_RELEVANCE_REFUSAL" in resp.failure_flags
    assert "CITATION_HALLUCINATION_STRIPPED" in resp.failure_flags
    assert "fabricated_paper::fake_chunk_999" not in resp.citations


def test_plan_and_execute_parallel_compound_query():
    """验证外层 Plan-and-Execute 拆解并发调用内层 Reflection 核验子图。"""
    agent = PaperVerifyAgent(corpus_dir=CORPUS_DIR, use_mock=True)
    resp = agent.run(
        "同时核验：PHF-Crop 在 VSTAR 上比 ViCrop 提高了多少，以及 DocVQA 准确率（Accuracy）是多少？"
    )
    assert any(t.action == "plan_execute_parallel" for t in resp.traces)
    assert resp.status == "CONFLICT"
    assert resp.calc_result and resp.calc_result.formatted == "6.28"
    assert "ANLS" in resp.answer and "6.28" in resp.answer
