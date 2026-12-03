"""核心核验 Agent：官方 LangGraph StateGraph + OpenAI SDK（支持 DeepSeek 官方 API，仅需 1 个 LLM）。"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from .retrieval import HybridRetriever, chunk_naive, chunk_table_aware, tokenize
from .schemas import (
    AgentState,
    FinalResponse,
    QueryConstraints,
    StepTrace,
    VerificationDecision,
)
from .tools import safe_python_calc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

PARSE_PROMPT = """抽取提问约束并判断是否需要 Plan-and-Execute 任务拆解，仅输出合法 JSON：
{"paper": "文档名或null", "metric": "指标名或null", "baseline": "基线或null", "needs_calculation": true/false, "search_keywords": ["3到6个中英文关键词"], "sub_questions": []}
规则：
- 单一问题或单一主张核验时，sub_questions 必须为空数组 []。
- 仅当提问明确包含 2–3 个独立子问题或跨多篇论文/多任务并行对比（如同时问 VSTAR 提升和 DocVQA 准确率，或对比两篇不同论文）时，把拆解后的 2–3 个独立原子子问题写入 sub_questions。"""

VERIFY_PROMPT = """你是严谨的科研文献核验员（融合 PaperQA2 证据相关性评分 RCS、逐格数值校验与口径审计）。严格对照检索证据与提问/待核验主张，先在 reasoning 中逐条核对涉及的模型行、指标列、正反否定词（如 not / outperforms / highest / lowest）与数值大小，再输出合法 JSON（status 必须与 draft_answer 结论完全一致）：
0. 先对检索证据与问题的相关性打分 evidence_relevance_score（0–10 整数；若检索到的文献与问题主题无关则为 0–2 并判 UNSUPPORTED）。
1. MATCH（对应科学主张 SUPPORTS）：证据充分且所有关键数值、排序方向与口径完全支持主张或问题；常见学术表头缩写（如 P/R/F1/B/C/R-1/Our Model）结合表题可明确对应时视为有效证据，切勿过度拒答。若需跨行/跨列算术或差值校验，把纯数学表达式填入 calc_expression（如 "68.06 - 61.78"），设 calc_scope_consistent=true 交 Python AST 沙箱精确验算。
2. CONFLICT（对应科学主张 REFUTES）：证据直接反驳主张（包括：数值不符、最优/最差模型错误、增减/高低方向相反、包含否定词导致与表值矛盾、或指标/单位口径冲突如问 Accuracy 原文报 ANLS / 问 billion 原文为 million）时设 status="CONFLICT"，在 conflict_detail 写清原文实测值与矛盾点，设 calc_scope_consistent=false、calc_expression=""。
3. UNSUPPORTED（对应科学主张 NOT ENOUGH INFO）：检索到的文献未涵盖该研究主题，或表格/摘要中根本未披露主张所称的关键变量、基线、数据集、年份或因果机制，无法证实也无法证伪时设 status="UNSUPPORTED"，严禁靠先验常识猜测。
4. AMBIGUOUS：仅用于开放提问缺少模型/实验维度且存在多个合理口径时设 status="AMBIGUOUS"（科学主张核验题不使用 AMBIGUOUS，只用 MATCH / CONFLICT / UNSUPPORTED）。
5. MISSING：仅当缺少对照基线或另一半表格且需要补查时设 status="MISSING" 并给出新的 missing_evidence_query。
6. cited_chunk_ids 只能填候选证据中真实出现的 CHUNK_ID，严禁编造。

输出字段：{"status":"MATCH|MISSING|CONFLICT|UNSUPPORTED|AMBIGUOUS","evidence_relevance_score":8,"reasoning":"","conflict_detail":"","missing_evidence_query":"","scope_and_baseline":"","cited_chunk_ids":[],"excluded_candidates":[{"chunk_id":"","reason":""}],"calc_expression":"","calc_scope_consistent":true,"draft_answer":""}"""

_REPORT_RE = re.compile(r"\[(?:Report|Paper)\s+([A-Za-z0-9_\.\-]+)\]")


def _extract_json(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    text = m.group(1) if m else cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]
    return json.loads(text)


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize(a, expand=False)), set(tokenize(b, expand=False))
    return len(sa & sb) / len(sa | sb) if (sa and sb) else 0.0


def format_working_memory(history: list[dict[str, str]] | None, keep_recent: int = 2) -> str:
    """工作记忆压缩：超过 2 轮时压缩早期问答为简明要点，保留近期原文用于指代消解。"""
    if not history:
        return ""
    cut = keep_recent * 2
    older, recent = (history[:-cut], history[-cut:]) if len(history) > cut else ([], history)
    parts = []
    if older:
        brief = [
            f"- {'曾问' if m.get('role') == 'user' else '结论'}：{str(m.get('content', '')).strip()[:72]}"
            for m in older[-6:]
        ]
        parts.append("【早期记忆摘要】\n" + "\n".join(brief))
    rec = [
        f"{'用户' if m.get('role') == 'user' else '助手'}：{str(m.get('content', '')).strip()[:240]}"
        for m in recent
    ]
    if rec:
        parts.append("【近期对话】\n" + "\n".join(rec))
    return "\n\n".join(parts)


class PaperVerifyAgent:
    """基于官方 LangGraph + OpenAI SDK 的可核验表格文档问答 Agent。"""

    def __init__(self, corpus_dir: Path | None = None, use_mock: bool = False) -> None:
        self.corpus_dir = corpus_dir or (PROJECT_ROOT / "data" / "corpus")
        self.use_mock = use_mock
        self.model = "OfflineMock" if use_mock else os.getenv("LLM_MODEL", "deepseek-chat")
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
        self.client = (
            None
            if use_mock
            else OpenAI(
                api_key=os.getenv("LLM_API_KEY", "EMPTY"),
                base_url=self.base_url,
                timeout=90.0,
                default_headers={"Accept-Encoding": "gzip, deflate"},
            )
        )
        self.reload_corpus()
        self.graph = self._compile_graph()

    def reload_corpus(self) -> int:
        self.naive_chunks = chunk_naive(self.corpus_dir)
        self.naive_retriever = HybridRetriever(
            self.naive_chunks, use_hybrid=False, allow_remote=False
        )
        self.table_chunks = chunk_table_aware(self.corpus_dir)
        self.hybrid_retriever = HybridRetriever(
            self.table_chunks, use_hybrid=True, allow_remote=not self.use_mock
        )
        return len(self.table_chunks)

    def _chat(self, system: str, user: str, json_mode: bool = False) -> tuple[str, int, float]:
        t0 = time.perf_counter()
        if self.use_mock:
            return self._mock_reply(system, user), 120, round((time.perf_counter() - t0) * 1000, 1)
        assert self.client is not None
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kwargs)
        tok = int(getattr(resp.usage, "total_tokens", 0) or 0)
        return (
            (resp.choices[0].message.content or ""),
            tok,
            round((time.perf_counter() - t0) * 1000, 1),
        )

    def _chat_stream(self, system: str, user: str) -> Iterator[str]:
        if self.use_mock:
            text = self._mock_reply(system, user)
            for i in range(0, len(text), 8):
                yield text[i : i + 8]
            return
        assert self.client is not None
        stream = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            stream=True,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        for chunk in stream:
            piece = chunk.choices[0].delta.content if chunk.choices else None
            if piece:
                yield piece

    def _chat_schema(self, system: str, user: str, schema_cls: type) -> tuple[Any, int, float]:
        raw, tok, ms = self._chat(system, user, json_mode=True)
        try:
            return schema_cls.model_validate(_extract_json(raw)), tok, ms
        except Exception as err:
            raw2, tok2, ms2 = self._chat(
                system,
                f"修复 JSON 校验错误（{err}），仅输出合法 JSON：\n{raw[:1000]}",
                json_mode=True,
            )
            return schema_cls.model_validate(_extract_json(raw2)), tok + tok2, ms + ms2

    def _compile_graph(self):
        """官方 LangGraph StateGraph：parse → retrieve → verify → (rewrite | calc | END)。"""

        def parse_node(state: AgentState) -> dict[str, Any]:
            q, hist = state["question"], state.get("history_text", "")
            traces = list(state.get("traces", []))
            m = _REPORT_RE.search(q)
            if m and not hist:
                c = QueryConstraints(
                    paper=m.group(1), search_keywords=tokenize(q, expand=False)[:8]
                )
                traces.append(
                    StepTrace(
                        step_idx=len(traces) + 1,
                        action="fast_route",
                        input_summary=q,
                        output_summary=c.model_dump_json(),
                        duration_ms=0.2,
                    )
                )
                return {"constraints": c, "traces": traces}
            prompt = f"{hist}\n\n用户问题：{q}" if hist else f"用户问题：{q}"
            c, tok, ms = self._chat_schema(PARSE_PROMPT, prompt, QueryConstraints)
            traces.append(
                StepTrace(
                    step_idx=len(traces) + 1,
                    action="parse_constraints",
                    input_summary=q,
                    output_summary=c.model_dump_json(),
                    duration_ms=ms,
                    tokens_used=tok,
                )
            )
            return {
                "constraints": c,
                "traces": traces,
                "llm_calls": state.get("llm_calls", 0) + 1,
                "total_tokens": state.get("total_tokens", 0) + tok,
            }

        def retrieve_node(state: AgentState) -> dict[str, Any]:
            t0 = time.perf_counter()
            c: QueryConstraints = state["constraints"]
            q = f"{state['question']} {' '.join(c.search_keywords[:5])}".strip()
            hits = self.hybrid_retriever.retrieve(q, top_k=5, doc_hint=c.paper)
            ids = {r.chunk.chunk_id for r in hits}
            traces = list(state.get("traces", []))
            traces.append(
                StepTrace(
                    step_idx=len(traces) + 1,
                    action="hybrid_retrieve",
                    input_summary=q,
                    output_summary=f"hits={[r.chunk.chunk_id for r in hits]}",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 1),
                )
            )
            return {"retrieved": hits, "seen_chunk_ids": ids, "traces": traces}

        def verify_node(state: AgentState) -> dict[str, Any]:
            hits = state.get("retrieved", [])
            valid_ids = {r.chunk.chunk_id for r in hits}
            evidence = "\n\n---\n\n".join(
                f"[CHUNK_ID: {r.chunk.chunk_id}] (doc={r.chunk.doc_id})\n{r.chunk.content}"
                for r in hits
            )
            hist = f"{state['history_text']}\n\n" if state.get("history_text") else ""
            prompt = f"{hist}用户问题：{state['question']}\n抽取约束：{state['constraints'].model_dump_json()}\n\n候选证据：\n{evidence}"
            dec, tok, ms = self._chat_schema(VERIFY_PROMPT, prompt, VerificationDecision)
            flags = list(state.get("failure_flags", []))
            # PaperQA2 风格强引用校验：清除任何未在候选证据中出现的编造引用
            clean_cites = [cid for cid in dec.cited_chunk_ids if cid in valid_ids]
            if len(clean_cites) < len(dec.cited_chunk_ids):
                flags.append("CITATION_HALLUCINATION_STRIPPED")
            dec.cited_chunk_ids = clean_cites
            # PaperQA2 风格 RCS 相关性过滤：低相关证据禁止输出 MATCH
            if dec.evidence_relevance_score <= 2 and dec.status == "MATCH":
                dec.status = "UNSUPPORTED"
                dec.conflict_detail = (
                    dec.conflict_detail or "RCS 证据相关性评分过低（≤2/10），转为保守拒答。"
                )
                flags.append("RCS_LOW_RELEVANCE_REFUSAL")
            traces = list(state.get("traces", []))
            traces.append(
                StepTrace(
                    step_idx=len(traces) + 1,
                    action="verify_evidence",
                    input_summary=f"chunks={len(hits)}",
                    output_summary=f"status={dec.status} rcs={dec.evidence_relevance_score}/10 calc={dec.calc_expression}",
                    duration_ms=ms,
                    tokens_used=tok,
                )
            )
            return {
                "decision": dec,
                "traces": traces,
                "failure_flags": flags,
                "llm_calls": state.get("llm_calls", 0) + 1,
                "total_tokens": state.get("total_tokens", 0) + tok,
            }

        def route_after_verify(state: AgentState) -> Literal["rewrite", "calc", "end"]:
            dec = state.get("decision")
            if dec is None:
                return "end"
            if dec.status == "MISSING":
                new_q = dec.missing_evidence_query.strip()
                if (
                    state.get("rewrites", 0) < 2
                    and new_q
                    and all(_jaccard(prev, new_q) < 0.80 for prev in state.get("seen_queries", []))
                ):
                    return "rewrite"
                dec.status = "UNSUPPORTED"
                dec.conflict_detail = (
                    dec.conflict_detail or "达到补查上限或查询重复，转为保守拒答。"
                )
                return "end"
            if dec.calc_expression:
                return "calc"
            return "end"

        def rewrite_node(state: AgentState) -> dict[str, Any]:
            t0 = time.perf_counter()
            new_q = state["decision"].missing_evidence_query
            extra = self.hybrid_retriever.retrieve(
                new_q, top_k=5, doc_hint=state["constraints"].paper
            )
            seen = set(state.get("seen_chunk_ids", set()))
            fresh = [r for r in extra if r.chunk.chunk_id not in seen]
            merged = (
                fresh[:3]
                + [
                    r
                    for r in state["retrieved"]
                    if r.chunk.chunk_id not in {x.chunk.chunk_id for x in fresh[:3]}
                ]
            )[:8]
            traces = list(state.get("traces", []))
            traces.append(
                StepTrace(
                    step_idx=len(traces) + 1,
                    action="rewrite_retrieve",
                    input_summary=new_q,
                    output_summary=f"new={len(fresh)}",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 1),
                )
            )
            return {
                "retrieved": merged,
                "seen_chunk_ids": seen | {r.chunk.chunk_id for r in extra},
                "seen_queries": state.get("seen_queries", []) + [new_q],
                "rewrites": state.get("rewrites", 0) + 1,
                "traces": traces,
            }

        def calc_node(state: AgentState) -> dict[str, Any]:
            dec: VerificationDecision = state["decision"]
            res = safe_python_calc(
                dec.calc_expression,
                scope_consistent=(dec.calc_scope_consistent and dec.status == "MATCH"),
            )
            traces = list(state.get("traces", []))
            traces.append(
                StepTrace(
                    step_idx=len(traces) + 1,
                    action="python_calc",
                    input_summary=dec.calc_expression,
                    output_summary=res.formatted if res.ok else (res.blocked_reason or res.error),
                )
            )
            return {"calc_result": res, "traces": traces}

        def route_after_parse(state: AgentState) -> Literal["plan_execute", "retrieve"]:
            c = state.get("constraints")
            if state.get("allow_plan", True) and c and len(c.sub_questions) >= 2:
                return "plan_execute"
            return "retrieve"

        def plan_execute_node(state: AgentState) -> dict[str, Any]:
            """Plan-and-Execute 并发执行节点：将 Planner 拆解的子问题并发派发给反思核验子图并汇总。"""
            t0 = time.perf_counter()
            sub_qs = [q.strip() for q in state["constraints"].sub_questions if q.strip()][:3]
            with ThreadPoolExecutor(max_workers=len(sub_qs)) as pool:
                sub_resps = list(
                    pool.map(
                        lambda sq: self.run(sq, pipeline="verify_agent", _allow_plan=False), sub_qs
                    )
                )

            sub_rows, cites, conflicts, draft_parts = [], [], [], []
            first_calc = None
            extra_calls = sum(r.llm_calls for r in sub_resps)
            extra_toks = sum(r.total_tokens for r in sub_resps)
            for idx, (sq, sr) in enumerate(zip(sub_qs, sub_resps), 1):
                sub_rows.append(
                    {
                        "sub_question": sq,
                        "status": sr.status,
                        "answer": sr.answer,
                        "citations": sr.citations,
                    }
                )
                for cid in sr.citations:
                    if cid not in cites:
                        cites.append(cid)
                if sr.status in {"CONFLICT", "UNSUPPORTED"} and sr.conflict_or_refusal_note:
                    conflicts.append(f"子任务{idx}({sr.status})：{sr.conflict_or_refusal_note}")
                if first_calc is None and sr.calc_result and sr.calc_result.ok:
                    first_calc = sr.calc_result
                draft_parts.append(f"**子任务 {idx}（{sr.status}）**：{sq}\n- {sr.answer}")

            statuses = {r.status for r in sub_resps}
            agg_status = (
                "CONFLICT"
                if "CONFLICT" in statuses
                else ("UNSUPPORTED" if statuses == {"UNSUPPORTED"} else "MATCH")
            )
            dec = VerificationDecision(
                status=agg_status,
                reasoning=f"Plan-and-Execute 并发完成 {len(sub_resps)} 个子核验任务",
                conflict_detail="；".join(conflicts),
                cited_chunk_ids=cites,
                draft_answer="\n\n".join(draft_parts),
            )
            traces = list(state.get("traces", []))
            traces.append(
                StepTrace(
                    step_idx=len(traces) + 1,
                    action="plan_execute_parallel",
                    input_summary=f"sub_questions={len(sub_qs)}",
                    output_summary=" | ".join(
                        f"#{i}:{r.status}" for i, r in enumerate(sub_resps, 1)
                    ),
                    duration_ms=round((time.perf_counter() - t0) * 1000, 1),
                    tokens_used=extra_toks,
                )
            )
            return {
                "sub_results": sub_rows,
                "decision": dec,
                "calc_result": first_calc,
                "traces": traces,
                "llm_calls": state.get("llm_calls", 0) + extra_calls,
                "total_tokens": state.get("total_tokens", 0) + extra_toks,
            }

        builder = StateGraph(AgentState)
        builder.add_node("parse", parse_node)
        builder.add_node("plan_execute", plan_execute_node)
        builder.add_node("retrieve", retrieve_node)
        builder.add_node("verify", verify_node)
        builder.add_node("rewrite", rewrite_node)
        builder.add_node("calc", calc_node)
        builder.add_edge(START, "parse")
        builder.add_conditional_edges(
            "parse", route_after_parse, {"plan_execute": "plan_execute", "retrieve": "retrieve"}
        )
        builder.add_edge("plan_execute", END)
        builder.add_edge("retrieve", "verify")
        builder.add_conditional_edges(
            "verify", route_after_verify, {"rewrite": "rewrite", "calc": "calc", "end": END}
        )
        builder.add_edge("rewrite", "verify")
        builder.add_edge("calc", END)
        return builder.compile(checkpointer=MemorySaver())

    def run(
        self,
        question: str,
        pipeline: str = "verify_agent",
        history: list[dict[str, str]] | None = None,
        thread_id: str | None = None,
        _allow_plan: bool = True,
    ) -> FinalResponse:
        t0 = time.perf_counter()
        if pipeline in {"naive_rag", "table_rag"}:
            ret = self.hybrid_retriever if pipeline == "table_rag" else self.naive_retriever
            m = _REPORT_RE.search(question)
            doc_hint = m.group(1) if (pipeline == "table_rag" and m) else None
            hits = ret.retrieve(question, top_k=5, doc_hint=doc_hint)
            ev = "\n\n---\n\n".join(
                f"[CHUNK_ID: {r.chunk.chunk_id}]\n{r.chunk.content}" for r in hits
            )
            ans, tok, ms = self._chat(
                "基于检索片段简洁回答问题或核验科学主张；若为科学主张核验，首行请明确写出判定标签 SUPPORTS / REFUTES / NOT ENOUGH INFO，并注明出处。",
                f"问题：{question}\n\n片段：\n{ev}",
            )
            return FinalResponse(
                question=question,
                pipeline=pipeline,
                mode="mock" if self.use_mock else "live",
                status="MATCH",
                answer=ans,
                citations=[r.chunk.chunk_id for r in hits[:2]],
                llm_calls=1,
                total_tokens=tok,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                retrieved_chunk_ids=[r.chunk.chunk_id for r in hits],
                traces=[
                    StepTrace(
                        step_idx=1,
                        action="direct_rag",
                        input_summary=question,
                        output_summary=ans[:120],
                        duration_ms=ms,
                        tokens_used=tok,
                    )
                ],
            )

        init_state: AgentState = {
            "question": question,
            "history_text": format_working_memory(history),
            "allow_plan": _allow_plan,
            "seen_queries": [question],
            "rewrites": 0,
            "traces": [],
            "failure_flags": [],
            "llm_calls": 0,
            "total_tokens": 0,
            "start_time": t0,
        }
        end_state = self.graph.invoke(
            init_state, config={"configurable": {"thread_id": thread_id or uuid.uuid4().hex}}
        )
        return self._to_response(end_state, t0)

    def stream(
        self, question: str, history: list[dict[str, str]] | None = None, memory_block: str = ""
    ) -> Iterator[dict[str, Any]]:
        """基于 LangGraph `graph.stream()` 实时推送思考节点 + OpenAI SDK 流式正文。"""
        t0 = time.perf_counter()
        state: AgentState = {
            "question": question,
            "history_text": format_working_memory(history),
            "seen_queries": [question],
            "rewrites": 0,
            "traces": [],
            "failure_flags": [],
            "llm_calls": 0,
            "total_tokens": 0,
            "start_time": t0,
        }
        cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}

        yield {"type": "thought", "text": "正在通过 LangGraph 状态图解析提问与检索文档…"}
        for event in self.graph.stream(state, config=cfg, stream_mode="updates"):
            for node, delta in event.items():
                state.update(delta)
                if node == "parse":
                    c = state["constraints"]
                    if len(c.sub_questions) >= 2:
                        yield {
                            "type": "thought",
                            "text": f"Plan-and-Execute 规划器将复合问题拆解为 {len(c.sub_questions)} 个子任务，准备并发核验…",
                        }
                    else:
                        yield {
                            "type": "thought",
                            "text": f"约束解析完成：文档={c.paper or '自动'}，指标={c.metric or '自动'}，基线={c.baseline or '无'}",
                        }
                elif node == "plan_execute":
                    for i, sr in enumerate(state.get("sub_results", []), 1):
                        yield {
                            "type": "thought",
                            "text": f"并发子任务 {i} 完成 [{sr['status']}]：{sr['sub_question']}",
                        }
                elif node == "retrieve":
                    ids = [r.chunk.chunk_id for r in state["retrieved"][:3]]
                    yield {
                        "type": "thought",
                        "text": f"混合检索命中 {len(state['retrieved'])} 个证据块（Top: {', '.join(ids)}）",
                    }
                elif node == "verify":
                    dec = state["decision"]
                    yield {
                        "type": "thought",
                        "text": f"五态审计判定：{dec.status}"
                        + (f" — {dec.reasoning[:100]}" if dec.reasoning else ""),
                    }
                elif node == "rewrite":
                    yield {
                        "type": "thought",
                        "text": f"触发定向补查：{state['decision'].missing_evidence_query}",
                    }
                elif node == "calc":
                    cr = state["calc_result"]
                    yield {
                        "type": "thought",
                        "text": f"Python AST 沙箱验算：{cr.expression} = {cr.formatted}"
                        if cr.ok
                        else f"计算拦截：{cr.blocked_reason or cr.error}",
                    }

        resp = self._to_response(state, t0)
        dec = state.get("decision")
        synth_sys = (
            "基于以下已核验的审计结果，用简洁自然的中文回复用户，严格保持数值、单位口径与出处一致。"
        )
        synth_user = f"{memory_block}\n用户问题：{question}\n核验状态：{resp.status}\n纠偏说明：{resp.conflict_or_refusal_note}\n验算：{resp.calc_result.model_dump() if resp.calc_result else '无'}\n核验草稿：{dec.draft_answer if dec else resp.answer}\n出处：{resp.citations}"
        out = []
        for piece in self._chat_stream(synth_sys, synth_user):
            out.append(piece)
            yield {"type": "token", "text": piece}
        resp.answer = "".join(out).strip() or resp.answer
        resp.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        yield {"type": "done", "response": resp.model_dump()}

    def _to_response(self, state: AgentState, t0: float) -> FinalResponse:
        dec = state.get("decision")
        cr = state.get("calc_result")
        hits = state.get("retrieved", [])
        ans = (dec.draft_answer if dec else "").strip()
        if cr and cr.ok and cr.formatted not in ans:
            ans = f"{ans}\n[AST 精确验算] {cr.expression} = {cr.formatted}"
        flags = list(state.get("failure_flags", []))
        if cr and cr.blocked_reason:
            flags.append(cr.blocked_reason)
        return FinalResponse(
            question=state["question"],
            pipeline="verify_agent",
            mode="mock" if self.use_mock else "live",
            status=dec.status if dec else "UNSUPPORTED",
            answer=ans,
            scope_and_baseline=dec.scope_and_baseline if dec else "",
            citations=(
                dec.cited_chunk_ids
                if dec and dec.cited_chunk_ids
                else [r.chunk.chunk_id for r in hits[:2]]
            ),
            conflict_or_refusal_note=dec.conflict_detail if dec else "",
            calc_result=cr,
            excluded_candidates=dec.excluded_candidates if dec else [],
            failure_flags=flags,
            llm_calls=state.get("llm_calls", 0),
            rewrite_count=state.get("rewrites", 0),
            total_tokens=state.get("total_tokens", 0),
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            retrieved_chunk_ids=[r.chunk.chunk_id for r in hits],
            traces=state.get("traces", []),
        )

    def _mock_reply(self, system: str, user: str) -> str:
        """极简离线测试桩（仅用于无 API Key 时的单测与体验）。"""
        if "抽取提问约束" in system:
            low_u = user.lower()
            if "vstar" in low_u and "docvqa" in low_u:
                return QueryConstraints(
                    paper="phf_crop",
                    search_keywords=["PHF-Crop", "VSTAR", "DocVQA"],
                    sub_questions=[
                        "PHF-Crop 在 LLaVA-1.5-7B 的 VSTAR 任务上，相比表现最好的 ViCrop 对照提高了多少分？",
                        "LLaVA-1.5-7B 在 DocVQA 上使用 PHF-Crop 的准确率（Accuracy）是多少？",
                    ],
                ).model_dump_json()
            paper = "phf_crop" if any(k in low_u for k in ["phf-crop", "docvqa", "vstar"]) else None
            return QueryConstraints(
                paper=paper, search_keywords=tokenize(user, expand=False)[:6]
            ).model_dump_json()
        if "核验员" in system or "审计员" in system:
            cids = re.findall(r"\[CHUNK_ID:\s*([^\]]+)\]", user)
            top = cids[0] if cids else "unknown"
            q_part = user.split("候选证据：", 1)[0].lower()
            if "docvqa" in q_part and ("准确率" in q_part or "accuracy" in q_part):
                return VerificationDecision(
                    status="CONFLICT",
                    conflict_detail="DocVQA 原文指标为 ANLS 而非 Accuracy。",
                    cited_chunk_ids=[top],
                    calc_scope_consistent=False,
                    draft_answer="口径冲突：DocVQA 原文报告的是 ANLS（32.38），而非 Accuracy。",
                ).model_dump_json()
            if "vstar" in q_part and "68.06" in user and "61.78" in user:
                return VerificationDecision(
                    status="MATCH",
                    scope_and_baseline="LLaVA-1.5-7B VSTAR",
                    cited_chunk_ids=[top],
                    calc_expression="68.06 - 61.78",
                    calc_scope_consistent=True,
                    draft_answer="LLaVA-1.5-7B 在 VSTAR 上 PHF-Crop (68.06) 较最强 ViCrop (61.78) 提高 6.28 分。",
                ).model_dump_json()
            return VerificationDecision(
                status="UNSUPPORTED",
                conflict_detail="原文未报告该指标。",
                cited_chunk_ids=[top],
                draft_answer="证据不足：原文未报告该指标。",
            ).model_dump_json()
        m = re.search(r"核验草稿：(.+?)(?:\n出处：|\Z)", user, flags=re.DOTALL)
        return m.group(1).strip() if m else "[Mock] 已完成检索。"
