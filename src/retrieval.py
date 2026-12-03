"""PDF 三线表解析 + 表文双层索引 + 混合检索（本地 BM25/TF-IDF RRF，可选接入远端 Embedding/Rerank）。"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from pathlib import Path

import fitz
import numpy as np
import requests

from .schemas import Chunk, RetrievedChunk

_CROSS_LINGUAL = {
    "准确率": ["accuracy", "acc"],
    "高分辨率": ["high-resolution", "hrbench", "vstar", "docvqa"],
    "消融": ["ablation", "single-step", "fusion"],
    "早停": ["early", "stop", "efficiency"],
    "延迟": ["latency", "ms"],
    "纯文本": ["text-only", "control"],
    "基线": ["baseline", "vicrop", "nocrop"],
}


def sanitize_doc_id(filename: str) -> str:
    safe = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_\-]+", "_", Path(filename).stem.strip()).strip("_")
    return (safe or "uploaded_doc")[:48]


def _rows_to_md(rows: list[list[str | None]]) -> str:
    cleaned = [[re.sub(r"\s+", " ", (c or "")).replace("|", "/").strip() for c in r] for r in rows]
    cleaned = [r for r in cleaned if any(r)]
    if len(cleaned) < 2:
        return ""
    w = max(len(r) for r in cleaned)
    norm = [r + [""] * (w - len(r)) for r in cleaned]
    return "\n".join(
        ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * w) + " |"]
        + ["| " + " | ".join(r) + " |" for r in norm[1:]]
    )


def pdf_bytes_to_markdown(
    pdf_bytes: bytes, title: str, max_pages: int = 30
) -> tuple[str, dict[str, int]]:
    """使用 PyMuPDF 提取正文与学术三线表（booktabs），按页生成 Markdown。"""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    use_pages, table_count = min(len(doc), max_pages), 0
    lines: list[str] = [f"# {title}", ""]

    for i in range(use_pages):
        page = doc[i]
        lines.extend([f"## Page {i + 1}", ""])
        table_bboxes, page_tables = [], []

        found = list(page.find_tables().tables)
        booktabs = not found
        if booktabs:
            found = list(
                page.find_tables(horizontal_strategy="lines", vertical_strategy="text").tables
            )

        for t in found:
            rows = t.extract()
            if booktabs and (
                len(rows) < 3
                or len(rows[0]) < 3
                or len(re.findall(r"\d+\.\d+", " ".join(c or "" for r in rows for c in r))) < 3
            ):
                continue
            md = _rows_to_md(rows)
            if md:
                table_count += 1
                table_bboxes.append(fitz.Rect(t.bbox))
                page_tables.append(
                    f"Table Caption: Table #{table_count} from {title} (Page {i + 1}).\n\n{md}"
                )

        h = page.rect.height
        blocks = []
        for x0, y0, x1, y1, txt, *_ in page.get_text("blocks"):
            rect = fitz.Rect(x0, y0, x1, y1)
            if y1 < h * 0.06 or y0 > h * 0.94 or any(rect.intersects(tb) for tb in table_bboxes):
                continue
            clean = re.sub(r"-\n(\w)", r"\1", str(txt)).strip()
            if clean:
                blocks.append((y0, x0, clean))
        for _, _, btxt in sorted(blocks, key=lambda b: (round(b[0] / 12), b[1])):
            lines.extend([btxt, ""])
        for tmd in page_tables:
            lines.extend([tmd, ""])

    total_pages = len(doc)
    doc.close()
    return "\n".join(lines).strip() + "\n", {
        "pages": use_pages,
        "total_pages": total_pages,
        "tables": table_count,
    }


def load_markdown_docs(corpus_dir: Path) -> list[tuple[str, str, str]]:
    docs = []
    for p in sorted(corpus_dir.glob("*.md")):
        raw = p.read_text(encoding="utf-8")
        title = next((ln[2:].strip() for ln in raw.splitlines() if ln.startswith("# ")), p.stem)
        docs.append((p.stem, title, raw))
    return docs


def chunk_naive(corpus_dir: Path, size: int = 260, overlap: int = 40) -> list[Chunk]:
    """基线 A 组：固定字数切分（对照展示切碎表头的问题）。"""
    chunks: list[Chunk] = []
    for doc_id, title, raw in load_markdown_docs(corpus_dir):
        i, idx = 0, 1
        while i < len(raw):
            seg = raw[i : i + size].strip()
            if seg:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}::naive_{idx:03d}",
                        doc_id=doc_id,
                        doc_title=title,
                        section="fixed",
                        chunk_type="text",
                        content=seg,
                        retrieval_text=f"{title}\n{seg}",
                    )
                )
                idx += 1
            i += max(1, size - overlap)
    return chunks


def chunk_table_aware(corpus_dir: Path) -> list[Chunk]:
    """表文分离双层切分：整表不拆散，单独构造自然语言表卡供检索/重排。"""
    chunks: list[Chunk] = []
    for doc_id, title, raw in load_markdown_docs(corpus_dir):
        section, caption, buf, tbl_lines = "Overview", "", [], []
        idx = 1

        def flush_text() -> None:
            nonlocal idx, caption
            text = "\n".join(buf).strip()
            buf.clear()
            if not text:
                return
            if "Table Caption:" in text:
                caption = text.split("Table Caption:", 1)[1].strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::text_{idx:03d}",
                    doc_id=doc_id,
                    doc_title=title,
                    section=section,
                    chunk_type="text",
                    content=text,
                    retrieval_text=f"{title} | {section}\n{text}",
                )
            )
            idx += 1

        def flush_table() -> None:
            nonlocal idx, caption
            if not tbl_lines:
                return
            md = "\n".join(tbl_lines).strip()
            rows = [
                [c.strip() for c in r.strip("|").split("|")]
                for r in tbl_lines
                if not re.match(r"^\|[\s:\-|]+\|$", r.strip())
            ]
            cols = ", ".join(c for c in (rows[0] if rows else []) if c)[:160]
            keys = ", ".join(r[0] for r in rows[1:12] if r and r[0])[:180]
            card = f"{title} | {section} | Caption: {caption or section} | Columns: {cols} | Rows: {keys}"
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::table_{idx:03d}",
                    doc_id=doc_id,
                    doc_title=title,
                    section=section,
                    chunk_type="table",
                    content=f"Table Caption: {caption}\n{md}" if caption else md,
                    retrieval_text=card,
                )
            )
            tbl_lines.clear()
            caption = ""
            idx += 1

        for ln in raw.splitlines():
            s = ln.strip()
            if s.startswith("## "):
                flush_table()
                flush_text()
                section = s[3:].strip()
            elif s.startswith("|") and s.endswith("|"):
                if not tbl_lines:
                    flush_text()
                tbl_lines.append(ln)
            elif not s:
                flush_table()
                flush_text()
            else:
                if tbl_lines:
                    flush_table()
                buf.append(ln)
        flush_table()
        flush_text()
    return chunks


def tokenize(text: str, expand: bool = True) -> list[str]:
    low = text.lower()
    en = re.findall(r"[a-z0-9]+(?:[.\-_/][a-z0-9]+)*", low)
    zh = re.findall(r"[\u4e00-\u9fff]", low)
    toks = en + zh + [zh[i] + zh[i + 1] for i in range(len(zh) - 1)]
    if expand:
        for k, vs in _CROSS_LINGUAL.items():
            if k in low:
                toks.extend(vs)
    return toks


class HybridRetriever:
    """默认零成本双语 BM25 + TF-IDF RRF 混合检索；配置了 Embedding/Rerank 环境变量时自动增强。"""

    def __init__(
        self, chunks: list[Chunk], use_hybrid: bool = True, allow_remote: bool = True
    ) -> None:
        self.chunks = chunks
        self.use_hybrid = use_hybrid
        self.doc_tfs = [
            Counter(
                tokenize(
                    f"{c.retrieval_text}\n{c.content}" if use_hybrid else c.retrieval_text,
                    expand=use_hybrid,
                )
            )
            for c in chunks
        ]
        self.doc_lens = [sum(tf.values()) for tf in self.doc_tfs]
        self.avgdl = sum(self.doc_lens) / max(1, len(chunks))
        df: Counter[str] = Counter()
        for tf in self.doc_tfs:
            for t in tf:
                df[t] += 1
        n = len(chunks)
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        self.tfidf = np.zeros((n, len(self.vocab)), dtype=np.float32)
        for i, tf in enumerate(self.doc_tfs):
            total = float(self.doc_lens[i] or 1)
            for t, cnt in tf.items():
                self.tfidf[i, self.vocab[t]] = (cnt / total) * self.idf[t]
            norm = float(np.linalg.norm(self.tfidf[i]))
            if norm > 0:
                self.tfidf[i] /= norm

        # 可选远端 Embedding / Rerank（不配或离线 mock 时自动回退本地）
        self.emb_url = os.getenv("EMBEDDING_BASE_URL", "").rstrip("/") if allow_remote else ""
        self.emb_model = os.getenv("EMBEDDING_MODEL", "").strip() if allow_remote else ""
        self.emb_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY", "")
        self.rerank_url = os.getenv("RERANK_BASE_URL", "").rstrip("/") if allow_remote else ""
        self.rerank_model = os.getenv("RERANK_MODEL", "").strip() if allow_remote else ""
        self.rerank_key = os.getenv("RERANK_API_KEY") or os.getenv("LLM_API_KEY", "")
        self.dense_mat = (
            self._embed([c.retrieval_text[:1500] for c in chunks])
            if (use_hybrid and self.emb_url and self.emb_model and chunks)
            else None
        )

    def _embed(self, texts: list[str]) -> np.ndarray | None:
        try:
            mats = []
            for i in range(0, len(texts), 32):
                r = requests.post(
                    f"{self.emb_url}/embeddings",
                    headers={"Authorization": f"Bearer {self.emb_key}"},
                    json={"model": self.emb_model, "input": texts[i : i + 32]},
                    timeout=45,
                )
                r.raise_for_status()
                mats.append(np.array([x["embedding"] for x in r.json()["data"]], dtype=np.float32))
            mat = np.vstack(mats)
            return mat / np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8, None)
        except Exception:
            return None

    def retrieve(
        self, query: str, top_k: int = 5, doc_hint: str | None = None
    ) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        q_toks = tokenize(query, expand=self.use_hybrid)
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        for t, cnt in Counter(q_toks).items():
            if t in self.vocab:
                q_vec[self.vocab[t]] = (cnt / max(1, len(q_toks))) * self.idf[t]
        norm = float(np.linalg.norm(q_vec))
        vec_scores = (
            (self.tfidf @ (q_vec / norm))
            if norm > 0
            else np.zeros(len(self.chunks), dtype=np.float32)
        )

        if not self.use_hybrid:
            order = np.argsort(-vec_scores)[:top_k]
            return [
                RetrievedChunk(
                    chunk=self.chunks[int(i)], score=round(float(vec_scores[int(i)]), 4), rank=r + 1
                )
                for r, i in enumerate(order)
            ]

        if self.dense_mat is not None:
            q_dense = self._embed([query])
            if q_dense is not None:
                vec_scores = (self.dense_mat @ q_dense[0]).astype(np.float32)

        bm25 = np.zeros(len(self.chunks), dtype=np.float32)
        for i, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[i] or 1
            bm25[i] = sum(
                self.idf.get(t, 0.0)
                * (tf[t] * 2.5)
                / (tf[t] + 1.5 * (0.25 + 0.75 * dl / max(1.0, self.avgdl)))
                for t in set(q_toks)
                if t in tf
            )

        b_rank = {int(idx): r + 1 for r, idx in enumerate(np.argsort(-bm25))}
        v_rank = {int(idx): r + 1 for r, idx in enumerate(np.argsort(-vec_scores))}
        q_low, hint_low = query.lower(), (doc_hint or "").lower().strip()
        explicit_docs = {c.doc_id for c in self.chunks if c.doc_id.lower() in q_low}

        scored = []
        for i, c in enumerate(self.chunks):
            if explicit_docs and c.doc_id not in explicit_docs:
                continue
            s = (
                (1.0 / (60 + b_rank[i]) + 1.0 / (60 + v_rank[i]))
                if (bm25[i] > 0 or vec_scores[i] > 0)
                else 0.0
            )
            if hint_low and (hint_low in c.doc_id.lower() or hint_low in c.doc_title.lower()):
                s *= 1.2
            scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        pool = [
            RetrievedChunk(chunk=self.chunks[i], score=round(s, 6), rank=r + 1)
            for r, (s, i) in enumerate(scored[: max(top_k * 2, 10)])
        ]

        if self.rerank_url and self.rerank_model and pool:
            try:
                r = requests.post(
                    f"{self.rerank_url}/rerank",
                    headers={"Authorization": f"Bearer {self.rerank_key}"},
                    json={
                        "model": self.rerank_model,
                        "query": query,
                        "documents": [
                            (
                                f"{x.chunk.retrieval_text}\n{x.chunk.content}"
                                if x.chunk.chunk_type == "table"
                                else x.chunk.retrieval_text
                            )[:1800]
                            for x in pool
                        ],
                        "top_n": top_k,
                    },
                    timeout=30,
                )
                r.raise_for_status()
                reranked = [
                    RetrievedChunk(
                        chunk=pool[int(row["index"])].chunk,
                        score=round(float(row["relevance_score"]), 6),
                        rank=rk,
                    )
                    for rk, row in enumerate(r.json().get("results", []), 1)
                ]
                # 防止 Cross-Encoder 散文偏见挤掉高 RRF 排名的主实验表
                seen_ids = {x.chunk.chunk_id for x in reranked}
                for cand in pool[:4]:
                    if cand.chunk.chunk_type == "table" and cand.chunk.chunk_id not in seen_ids:
                        reranked = (reranked[: max(1, top_k - 1)] + [cand])[:top_k]
                        seen_ids.add(cand.chunk.chunk_id)
                        break
                return reranked
            except Exception:
                pass
        return pool[:top_k]
