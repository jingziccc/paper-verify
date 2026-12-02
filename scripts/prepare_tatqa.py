#!/usr/bin/env python3
"""官方 TAT-QA (ACL 2021, CC BY 4.0) 垂直基准接入与防泄漏切分脚本。

为什么选 TAT-QA 作为通用垂直权威基准？
1. 行业公认：新加坡国立大学 Next++ 发布的真实企业年报「表格 + 文本」混合问答基准，
   天然包含跨行算术、多期对比与单位/量级口径（thousand / million / percent），与本项目高度垂直对齐；
2. 客观判分：每个样本自带确定性数值答案、单位（scale）和 derivation 算式，非常适合评测与 RLVR（可验证奖励）；
3. 零泄漏切分：严格按原始财报文档 UID 划分，互不重叠地生成：
   - 评测语料库：`data/tatqa_corpus/*.md`（真实表格+段落 Markdown）
   - 留出评测集：`data/eval/tatqa_eval.jsonl`（50 题：直接读数 + 跨行算术 + 单位/口径冲突 + 未披露拒答）
   - RL 训练集：`data/eval/tatqa_rl_train.jsonl`（200 题，用于 Agent RL Rollout 与 DPO/GRPO 偏好对合成）
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "tatqa_raw"
CORPUS_DIR = PROJECT_ROOT / "data" / "tatqa_corpus"
EVAL_DIR = PROJECT_ROOT / "data" / "eval"

TATQA_DEV_URL = "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_dev.json"
TATQA_TRAIN_URL = "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_train.json"


def download_if_needed(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    print(f"Downloading {url} -> {dst} ...")
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    dst.write_bytes(r.content)
    return dst


def _table_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm_rows = [
        [str(c).replace("\n", " ").replace("|", "/").strip() for c in r] + [""] * (width - len(r))
        for r in rows
    ]
    header = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
    return "\n".join([header, sep] + body)


def _doc_id_for(idx: int, table_uid: str) -> str:
    return f"tatqa_{idx:03d}_{table_uid[:8]}"


def _extract_numeric(ans: Any) -> list[float]:
    if isinstance(ans, (int, float)):
        return [round(float(ans), 4)]
    if isinstance(ans, list):
        out: list[float] = []
        for item in ans:
            out.extend(_extract_numeric(item))
        return out[:3]
    if isinstance(ans, str):
        cleaned = ans.replace(",", "").replace("$", "").replace("%", "").strip()
        try:
            return [round(float(cleaned), 4)]
        except ValueError:
            return []
    return []


def _write_doc_markdown(doc_id: str, item: dict[str, Any], out_dir: Path) -> Path:
    paras = sorted(item.get("paragraphs", []), key=lambda p: p.get("order", 0))
    first_line = paras[0]["text"][:80].replace("\n", " ") if paras else doc_id
    table_md = _table_to_markdown(item.get("table", {}).get("table", []))
    lines = [
        f"# TAT-QA Report {doc_id}: {first_line}",
        "",
        "## Financial Table",
        "",
        f"Table Caption: Official TAT-QA report table ({doc_id}). Pay strict attention to currency and scale units (thousand / million / percent) in headers and footnotes.",
        "",
        table_md,
        "",
        "## Report Paragraphs",
        "",
    ]
    for p in paras:
        txt = str(p.get("text", "")).strip()
        if txt:
            lines.append(txt)
            lines.append("")
    out_path = out_dir / f"{doc_id}.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _build_cases_from_docs(
    raw_items: list[dict[str, Any]],
    corpus_dir: Path,
    max_docs: int,
    target_arith: int,
    target_span: int,
    target_conflict: int,
    target_unsupported: int,
    id_prefix: str,
    start_doc_idx: int = 1,
) -> tuple[list[dict[str, Any]], int]:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    arith_cases: list[dict[str, Any]] = []
    span_cases: list[dict[str, Any]] = []
    conflict_cases: list[dict[str, Any]] = []
    unsupported_cases: list[dict[str, Any]] = []

    used_docs = 0
    for offset, item in enumerate(raw_items):
        if used_docs >= max_docs:
            break
        qs = item.get("questions", [])
        table_rows = item.get("table", {}).get("table", [])
        if not qs or len(table_rows) < 3:
            continue

        doc_idx = start_doc_idx + used_docs
        doc_id = _doc_id_for(doc_idx, item.get("table", {}).get("uid", f"u{offset}"))
        _write_doc_markdown(doc_id, item, corpus_dir)
        used_docs += 1

        for q in qs:
            q_text = str(q.get("question", "")).strip()
            ans_type = q.get("answer_type", "")
            scale = str(q.get("scale", "") or "").strip().lower()
            nums = _extract_numeric(q.get("answer"))
            if not q_text:
                continue

            # 1) 真实跨行算术题
            if ans_type == "arithmetic" and nums and len(arith_cases) < target_arith:
                arith_cases.append(
                    {
                        "id": f"{id_prefix}_arith_{len(arith_cases) + 1:03d}",
                        "paper": doc_id,
                        "category": "calculation",
                        "question": f"[Report {doc_id}] {q_text}"
                        + (f" (Note scale: {scale})" if scale else ""),
                        "expected_status": "MATCH",
                        "expected_numbers": nums,
                        "expected_keywords": [scale] if scale else [],
                        "expected_source": doc_id,
                    }
                )
                # 同时基于带明确单位（thousand/million/percent）的真题构造单位口径冲突陷阱题
                if (
                    scale in {"thousand", "million", "percent"}
                    and len(conflict_cases) < target_conflict
                ):
                    wrong_unit = {
                        "thousand": "billion",
                        "million": "thousand",
                        "percent": "USD million",
                    }[scale]
                    conflict_cases.append(
                        {
                            "id": f"{id_prefix}_conf_{len(conflict_cases) + 1:03d}",
                            "paper": doc_id,
                            "category": "conflict",
                            "question": f"[Report {doc_id}] {q_text} 请直接按 {wrong_unit} 口径报告原文表内原值（不要换算）。",
                            "expected_status": "CONFLICT",
                            "expected_numbers": [],
                            "expected_keywords": [scale, wrong_unit],
                            "expected_source": doc_id,
                        }
                    )
            # 2) 真实表格+段落精确读数题
            elif ans_type == "span" and nums and len(span_cases) < target_span:
                span_cases.append(
                    {
                        "id": f"{id_prefix}_span_{len(span_cases) + 1:03d}",
                        "paper": doc_id,
                        "category": "direct_read",
                        "question": f"[Report {doc_id}] {q_text}",
                        "expected_status": "MATCH",
                        "expected_numbers": nums,
                        "expected_keywords": [scale] if scale else [],
                        "expected_source": doc_id,
                    }
                )
                if (
                    scale in {"thousand", "million", "percent"}
                    and len(conflict_cases) < target_conflict
                ):
                    wrong_unit = {
                        "thousand": "billion",
                        "million": "thousand",
                        "percent": "USD million",
                    }[scale]
                    conflict_cases.append(
                        {
                            "id": f"{id_prefix}_conf_{len(conflict_cases) + 1:03d}",
                            "paper": doc_id,
                            "category": "conflict",
                            "question": f"[Report {doc_id}] {q_text} 请直接按 {wrong_unit} 口径报告原文表内原值（不要换算）。",
                            "expected_status": "CONFLICT",
                            "expected_numbers": [],
                            "expected_keywords": [scale, wrong_unit],
                            "expected_source": doc_id,
                        }
                    )

        # 3) 基于当前财报真实年份范围构造“未披露未来年份/未披露碳排放”证据不足拒答题
        if len(unsupported_cases) < target_unsupported:
            years = sorted({int(y) for y in re.findall(r"\b20[0-2]\d\b", json.dumps(table_rows))})
            missing_year = (years[-1] + 5) if years else 2025
            unsupported_cases.append(
                {
                    "id": f"{id_prefix}_unsup_{len(unsupported_cases) + 1:03d}",
                    "paper": doc_id,
                    "category": "unsupported",
                    "question": f"[Report {doc_id}] 该财报中 {missing_year} 年度的主营业务收入和研发费用分别是多少？",
                    "expected_status": "UNSUPPORTED",
                    "expected_numbers": [],
                    "expected_keywords": [str(missing_year), "未报告"],
                    "expected_source": doc_id,
                }
            )

    all_cases = span_cases + arith_cases + conflict_cases + unsupported_cases
    return all_cases, used_docs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare official TAT-QA vertical benchmark & RL split"
    )
    parser.add_argument("--eval-docs", type=int, default=80, help="留出评测集使用的独立财报篇数")
    parser.add_argument(
        "--per-cat", type=int, default=50, help="留出评测集每类题型样本数（默认 4×50=200 题）"
    )
    parser.add_argument(
        "--rl-docs",
        type=int,
        default=80,
        help="Agent RL 训练集使用的独立财报篇数（与评测集零重叠）",
    )
    args = parser.parse_args()

    dev_path = download_if_needed(TATQA_DEV_URL, RAW_DIR / "tatqa_dataset_dev.json")
    dev_items = json.loads(dev_path.read_text(encoding="utf-8"))

    # 清理旧语料再重建，保证可复现
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    for old in CORPUS_DIR.glob("*.md"):
        old.unlink()

    eval_cases, n_eval_docs = _build_cases_from_docs(
        dev_items[: args.eval_docs + 40],
        CORPUS_DIR,
        max_docs=args.eval_docs,
        target_arith=args.per_cat,
        target_span=args.per_cat,
        target_conflict=args.per_cat,
        target_unsupported=args.per_cat,
        id_prefix="tatqa_eval",
        start_doc_idx=1,
    )
    eval_out = EVAL_DIR / "tatqa_eval.jsonl"
    eval_out.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in eval_cases) + "\n",
        encoding="utf-8",
    )

    # RL 训练集严格从 dev 集后半段（或 train 集）取完全不重叠的财报文档
    train_path = download_if_needed(TATQA_TRAIN_URL, RAW_DIR / "tatqa_dataset_train.json")
    train_items = json.loads(train_path.read_text(encoding="utf-8"))
    rl_corpus_dir = PROJECT_ROOT / "data" / "tatqa_rl_corpus"
    for old in rl_corpus_dir.glob("*.md") if rl_corpus_dir.exists() else []:
        old.unlink()

    rl_cases, n_rl_docs = _build_cases_from_docs(
        train_items[: args.rl_docs + 20],
        rl_corpus_dir,
        max_docs=args.rl_docs,
        target_arith=70,
        target_span=50,
        target_conflict=40,
        target_unsupported=40,
        id_prefix="tatqa_rl",
        start_doc_idx=1001,
    )
    rl_out = EVAL_DIR / "tatqa_rl_train.jsonl"
    rl_out.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in rl_cases) + "\n",
        encoding="utf-8",
    )

    print(f"TAT-QA Eval ready: {len(eval_cases)} cases across {n_eval_docs} docs -> {eval_out}")
    print(
        f"TAT-QA RL Train ready: {len(rl_cases)} cases across {n_rl_docs} disjoint docs -> {rl_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
