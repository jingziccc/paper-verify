"""FastAPI + SQLite 后端：PDF 热入库、SSE 实时思考流、事实隔离偏好记忆与离线大屏导出。"""

from __future__ import annotations

import base64
import json
import os
import re
import sqlite3
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .agent import PROJECT_ROOT, PaperVerifyAgent
from .retrieval import load_markdown_docs, pdf_bytes_to_markdown, sanitize_doc_id

WEB_TEMPLATE = PROJECT_ROOT / "web" / "index.html"

STARTERS = [
    (
        "测口径冲突纠偏",
        "问 DocVQA 准确率，看 Agent 能否识别原文报的是 ANLS 并纠偏",
        "LLaVA-1.5-7B 在 DocVQA 上使用 PHF-Crop 的准确率（Accuracy）是多少？",
    ),
    (
        "测跨行查表与 AST 验算",
        "从主结果表定位两个方法数值，交 Python AST 沙箱精确算差值",
        "PHF-Crop 在 LLaVA-1.5-7B 的 VSTAR 任务上，相比表现最好的 ViCrop 对照提高了多少分？",
    ),
    (
        "测证据不足拒答",
        "问原文未测的推理延迟毫秒，验证是否拒绝编造",
        "PHF-Crop 的早停机制让 LLaVA 在 HRBench-4K 上的实际推理延迟降低了多少毫秒？",
    ),
    (
        "测 Plan-and-Execute 并发拆解",
        "复合提问自动拆为 2 个子任务并发核验（VSTAR AST 算差值 + DocVQA 口径纠偏）",
        "请同时核验两件事：1）PHF-Crop 在 LLaVA-1.5-7B 的 VSTAR 上比最强 ViCrop 提高了多少分？2）LLaVA-1.5-7B 在 DocVQA 上使用 PHF-Crop 的准确率（Accuracy）是多少？",
    ),
]


class SQLiteStore:
    """轻量 SQLite 存储：管理多轮会话 + 事实隔离的用户偏好记忆。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, title TEXT, updated_at TEXT)"
            )
            c.execute(
                "CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, payload_json TEXT, created_at TEXT, FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE)"
            )
            c.execute(
                "CREATE TABLE IF NOT EXISTS user_memory (key TEXT PRIMARY KEY, value TEXT, updated_at TEXT)"
            )

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _hydrate(self, c: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        msgs = c.execute(
            "SELECT role, content, payload_json FROM messages WHERE session_id=? ORDER BY id",
            (row["id"],),
        ).fetchall()
        return {
            "id": row["id"],
            "title": row["title"],
            "updated_at": row["updated_at"],
            "messages": [
                {
                    "role": m["role"],
                    "content": m["content"],
                    **json.loads(m["payload_json"] or "{}"),
                }
                for m in msgs
            ],
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._conn() as c:
            return [
                self._hydrate(c, r)
                for r in c.execute(
                    "SELECT * FROM sessions ORDER BY updated_at DESC, rowid DESC"
                ).fetchall()
            ]

    def create_session(self, title: str = "新对话") -> dict[str, Any]:
        sid, now = uuid.uuid4().hex[:10], datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as c:
            c.execute("INSERT INTO sessions VALUES (?, ?, ?)", (sid, title or "新对话", now))
        return {"id": sid, "title": title or "新对话", "updated_at": now, "messages": []}

    def get_session(self, sid: str) -> dict[str, Any] | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
            return self._hydrate(c, r) if r else None

    def delete_session(self, sid: str) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM sessions WHERE id=?", (sid,)).rowcount > 0

    def append_turn(self, sid: str, user_text: str, payload: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        short = user_text[:22] + ("…" if len(user_text) > 22 else "")
        with self._conn() as c:
            r = c.execute("SELECT title FROM sessions WHERE id=?", (sid,)).fetchone()
            if not r:
                c.execute("INSERT INTO sessions VALUES (?, ?, ?)", (sid, short, now))
            else:
                c.execute(
                    "UPDATE sessions SET title=?, updated_at=? WHERE id=?",
                    (short if r["title"] == "新对话" else r["title"], now, sid),
                )
            c.execute(
                "INSERT INTO messages (session_id, role, content, payload_json, created_at) VALUES (?, 'user', ?, '{}', ?)",
                (sid, user_text, now),
            )
            extra = {k: v for k, v in payload.items() if k != "content"}
            c.execute(
                "INSERT INTO messages (session_id, role, content, payload_json, created_at) VALUES (?, 'assistant', ?, ?, ?)",
                (sid, str(payload.get("content", "")), json.dumps(extra, ensure_ascii=False), now),
            )
            return self._hydrate(
                c, c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
            )

    def list_memories(self) -> list[dict[str, str]]:
        with self._conn() as c:
            return [
                dict(r)
                for r in c.execute(
                    "SELECT key, value, updated_at FROM user_memory ORDER BY updated_at DESC"
                ).fetchall()
            ]

    def set_memory(self, key: str, value: str) -> dict[str, str]:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as c:
            c.execute(
                "INSERT INTO user_memory VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (key.strip()[:32], value.strip()[:120], now),
            )
        return {"key": key.strip()[:32], "value": value.strip()[:120], "updated_at": now}

    def delete_memory(self, key: str) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM user_memory WHERE key=?", (key.strip(),)).rowcount > 0

    def memory_prompt(self) -> str:
        items = self.list_memories()
        if not items:
            return ""
        return "用户偏好记忆（仅控制风格，绝不可覆盖原文事实）：\n" + "\n".join(
            f"- {m['key']}：{m['value']}" for m in items[:6]
        )


def load_traces_jsonl(trace_path: Path) -> dict[str, Any]:
    records = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_pipe: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_pipe.setdefault(rec["pipeline"], []).append(rec)
    summaries = []
    for pipe in ["naive_rag", "table_rag", "verify_agent"]:
        items = by_pipe.get(pipe, [])
        if not items:
            continue
        total, passed = len(items), sum(1 for x in items if x["passed"])
        traps = [x for x in items if x["category"] in {"conflict", "unsupported", "ambiguous"}]
        unsup = [x for x in items if x["category"] == "unsupported"]
        lats = sorted(float(x["response"].get("latency_ms", 0)) for x in items)
        p95 = lats[min(len(lats) - 1, int(0.95 * (len(lats) - 1)))]
        cat_rates: dict[str, dict[str, int]] = {}
        for x in items:
            c = cat_rates.setdefault(x["category"], {"passed": 0, "total": 0})
            c["total"] += 1
            c["passed"] += int(bool(x["passed"]))
        summaries.append(
            {
                "pipeline": pipe,
                "total": total,
                "passed": passed,
                "pass_rate": round(100 * passed / total, 1),
                "trap_passed": sum(1 for x in traps if x["passed"]),
                "trap_total": len(traps),
                "trap_rate": round(
                    100 * sum(1 for x in traps if x["passed"]) / max(1, len(traps)), 1
                ),
                "unsupported_passed": sum(1 for x in unsup if x["passed"]),
                "unsupported_total": len(unsup),
                "avg_llm_calls": round(
                    sum(x["response"].get("llm_calls", 0) for x in items) / total, 2
                ),
                "avg_tokens": round(
                    sum(x["response"].get("total_tokens", 0) for x in items) / total, 1
                ),
                "p95_latency_ms": round(p95, 1),
                "loop_guard_hits": sum(
                    1
                    for x in items
                    if any(
                        f.startswith(("LOOP_", "FUSE_"))
                        for f in x["response"].get("failure_flags", [])
                    )
                ),
                "category_rates": cat_rates,
                "failure_breakdown": dict(
                    Counter(x["root_cause"] for x in items if not x["passed"])
                ),
            }
        )
    by_case: dict[str, dict[str, Any]] = {}
    for rec in records:
        cid = rec["case_id"]
        by_case.setdefault(
            cid,
            {
                "case_id": cid,
                "category": rec["category"],
                "question": rec["response"].get("question", ""),
                "pipelines": {},
            },
        )
        by_case[cid]["pipelines"][rec["pipeline"]] = {
            "passed": rec["passed"],
            "root_cause": rec["root_cause"],
            **rec["response"],
        }
    return {"source_file": trace_path.name, "summaries": summaries, "cases": list(by_case.values())}


def _find_latest_trace(output_dir: Path) -> Path | None:
    if not output_dir.exists():
        return None
    for pat in ("traces_tatqa_live_*.jsonl", "traces_holdout_live_*.jsonl", "traces_*.jsonl"):
        hits = sorted(output_dir.glob(pat), reverse=True)
        if hits:
            return hits[0]
    return None


def _render_html(
    eval_data: dict[str, Any] | None,
    runtime: dict[str, str],
    corpus_dir: Path,
    interactive: bool,
    sessions: list[dict[str, Any]] | None = None,
) -> str:
    corpus = [{"doc_id": d, "title": t, "content": r} for d, t, r in load_markdown_docs(corpus_dir)]
    boot = json.dumps(
        {
            "interactive": interactive,
            "runtime": runtime,
            "starters": STARTERS,
            "eval": eval_data,
            "corpus": corpus,
            "sessions": sessions or [],
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")
    return WEB_TEMPLATE.read_text(encoding="utf-8").replace("__BOOT_JSON__", boot)


def export_static_dashboard(
    corpus_dir: Path, output_dir: Path, trace_path: Path | None = None
) -> Path:
    target = trace_path or _find_latest_trace(output_dir)
    payload = load_traces_jsonl(target) if target else None
    runtime = {
        "model": os.getenv("LLM_MODEL", "deepseek-chat"),
        "rerank_model": os.getenv("RERANK_MODEL", ""),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / (
        (target.stem.replace("traces_", "dashboard_") if target else "dashboard_latest") + ".html"
    )
    out.write_text(_render_html(payload, runtime, corpus_dir, interactive=False), encoding="utf-8")
    return out


class ChatReq(BaseModel):
    session_id: str = ""
    question: str = Field(..., min_length=1)


class UploadReq(BaseModel):
    filename: str = Field(..., min_length=1)
    content_b64: str = Field(..., min_length=1)


class MemoryReq(BaseModel):
    key: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)


def create_app(
    corpus_dir: Path | None = None, output_dir: Path | None = None, use_mock: bool = False
) -> FastAPI:
    agent = PaperVerifyAgent(corpus_dir=corpus_dir, use_mock=use_mock)
    out_dir = output_dir or (PROJECT_ROOT / "outputs")
    store = SQLiteStore(out_dir / "chat.db")
    runtime = {
        "model": agent.model,
        "rerank_model": "" if use_mock else os.getenv("RERANK_MODEL", ""),
    }
    app = FastAPI(title="PaperVerify API", version="2.0.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        t = _find_latest_trace(out_dir)
        return _render_html(
            load_traces_jsonl(t) if t else None,
            runtime,
            agent.corpus_dir,
            interactive=True,
            sessions=store.list_sessions(),
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "runtime": runtime,
            "docs": sorted({c.doc_id for c in agent.table_chunks}),
        }

    @app.get("/api/corpus")
    def get_corpus() -> dict[str, Any]:
        return {
            "corpus": [
                {"doc_id": d, "title": t, "content": r}
                for d, t, r in load_markdown_docs(agent.corpus_dir)
            ]
        }

    @app.post("/api/corpus/upload")
    def upload_doc(req: UploadReq) -> dict[str, Any]:
        ext = Path(req.filename).suffix.lower()
        if ext not in {".pdf", ".md", ".txt"}:
            raise HTTPException(400, "仅支持 .pdf / .md / .txt")
        raw = base64.b64decode(req.content_b64)
        doc_id = sanitize_doc_id(req.filename)
        md, meta = (
            pdf_bytes_to_markdown(raw, Path(req.filename).stem)
            if ext == ".pdf"
            else (raw.decode("utf-8", errors="replace"), {"format": ext.lstrip(".")})
        )
        (agent.corpus_dir / f"{doc_id}.md").write_text(md, encoding="utf-8")
        chunks = agent.reload_corpus()
        return {
            "ok": True,
            "doc_id": doc_id,
            "chunks_total": chunks,
            "meta": meta,
            "corpus": get_corpus()["corpus"],
        }

    @app.delete("/api/corpus/{doc_id}")
    def delete_doc(doc_id: str) -> dict[str, Any]:
        target = agent.corpus_dir / f"{sanitize_doc_id(doc_id)}.md"
        if not target.exists():
            raise HTTPException(404, "文档不存在")
        target.unlink()
        return {
            "deleted": True,
            "chunks_total": agent.reload_corpus(),
            "corpus": get_corpus()["corpus"],
        }

    @app.get("/api/sessions")
    def list_sessions() -> dict[str, Any]:
        return {"sessions": store.list_sessions()}

    @app.post("/api/sessions")
    def new_session(body: dict[str, str] | None = None) -> dict[str, Any]:
        return store.create_session((body or {}).get("title", "新对话"))

    @app.delete("/api/sessions/{sid}")
    def del_session(sid: str) -> dict[str, bool]:
        return {"deleted": store.delete_session(sid)}

    @app.get("/api/memory")
    def list_mem() -> dict[str, Any]:
        return {"memories": store.list_memories()}

    @app.post("/api/memory")
    def save_mem(req: MemoryReq) -> dict[str, Any]:
        return {
            "ok": True,
            "item": store.set_memory(req.key, req.value),
            "memories": store.list_memories(),
        }

    @app.delete("/api/memory/{key}")
    def del_mem(key: str) -> dict[str, Any]:
        return {"deleted": store.delete_memory(key), "memories": store.list_memories()}

    @app.post("/api/chat/stream")
    def chat_stream(req: ChatReq) -> StreamingResponse:
        q = req.question.strip()
        sid = req.session_id.strip() or uuid.uuid4().hex[:10]
        existing = store.get_session(sid)
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in (existing["messages"] if existing else [])
            if m.get("content")
        ]
        if m := re.search(r"(?:以后|默认|记住).*?(?:用|输出|保留)(.{2,36})", q):
            if not re.search(r"\d+\.\d+", m.group(1)):
                store.set_memory("输出偏好", m.group(1).strip("。！？ "))

        def gen():
            thoughts: list[str] = []
            for ev in agent.stream(q, history=history, memory_block=store.memory_prompt()):
                if ev["type"] == "thought":
                    thoughts.append(ev["text"])
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                elif ev["type"] == "token":
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                elif ev["type"] == "done":
                    resp = ev["response"]
                    sess = store.append_turn(
                        sid,
                        q,
                        {
                            "compare": False,
                            "content": resp["answer"],
                            "response": resp,
                            "thoughts": thoughts,
                        },
                    )
                    yield f"data: {json.dumps({'type': 'done', 'session': sess, 'response': resp, 'thoughts': thoughts}, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def start_server(host: str = "127.0.0.1", port: int = 8765, use_mock: bool = False) -> None:
    app = create_app(use_mock=use_mock)
    print(
        f"PaperVerify (LangGraph + FastAPI) 已启动: http://{host}:{port}  (Swagger: /docs)",
        flush=True,
    )
    uvicorn.run(app, host=host, port=port, log_level="warning")
