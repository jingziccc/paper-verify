"""核心数据结构与 LangGraph 状态定义。"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

VerificationStatus = Literal["MATCH", "MISSING", "CONFLICT", "UNSUPPORTED", "AMBIGUOUS"]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    chunk_type: Literal["text", "table"]
    content: str
    retrieval_text: str


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int = 0


class QueryConstraints(BaseModel):
    paper: str | None = None
    metric: str | None = None
    baseline: str | None = None
    needs_calculation: bool = False
    search_keywords: list[str] = Field(default_factory=list)
    sub_questions: list[str] = Field(default_factory=list)


class ExcludedCandidate(BaseModel):
    chunk_id: str
    reason: str


class VerificationDecision(BaseModel):
    status: VerificationStatus
    evidence_relevance_score: int = Field(default=8, ge=0, le=10)
    reasoning: str = ""
    conflict_detail: str = ""
    missing_evidence_query: str = ""
    scope_and_baseline: str = ""
    cited_chunk_ids: list[str] = Field(default_factory=list)
    excluded_candidates: list[ExcludedCandidate] = Field(default_factory=list)
    calc_expression: str = ""
    calc_scope_consistent: bool = True
    draft_answer: str = ""


class CalcResult(BaseModel):
    ok: bool
    expression: str
    value: float | None = None
    formatted: str = ""
    error: str = ""
    blocked_reason: str = ""


class StepTrace(BaseModel):
    step_idx: int
    action: str
    input_summary: str
    output_summary: str
    duration_ms: float = 0.0
    tokens_used: int = 0
    warning_flag: str = ""


class FinalResponse(BaseModel):
    question: str
    pipeline: str
    mode: str = "live"
    status: VerificationStatus = "MATCH"
    answer: str = ""
    scope_and_baseline: str = ""
    citations: list[str] = Field(default_factory=list)
    conflict_or_refusal_note: str = ""
    calc_result: CalcResult | None = None
    excluded_candidates: list[ExcludedCandidate] = Field(default_factory=list)
    degraded: bool = False
    failure_flags: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    rewrite_count: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    traces: list[StepTrace] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    """LangGraph 状态图流转状态（外层 Plan-and-Execute + 内层 Reflection 核验）。"""

    question: str
    history_text: str
    allow_plan: bool
    constraints: QueryConstraints
    sub_results: list[dict[str, Any]]
    retrieved: list[RetrievedChunk]
    seen_chunk_ids: set[str]
    seen_queries: list[str]
    rewrites: int
    decision: VerificationDecision | None
    calc_result: CalcResult | None
    traces: list[StepTrace]
    failure_flags: list[str]
    llm_calls: int
    total_tokens: int
    start_time: float
    degraded: bool
