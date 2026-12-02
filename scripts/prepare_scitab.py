#!/usr/bin/env python3
"""下载并预处理 EMNLP 2023 SCITAB 科研论文表格主张核验公开数据集（XinyuanLu00/SciTab）。"""

from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCITAB_URL = "https://raw.githubusercontent.com/XinyuanLu00/SciTab/main/dataset/sci_tab.json"

LABEL_MAP = {
    "supports": ("supports", "MATCH"),
    "refutes": ("refutes", "CONFLICT"),
    "not enough info": ("not_enough_info", "UNSUPPORTED"),
}


def _clean_cell(val: str) -> str:
    text = str(val or "").replace("[BOLD]", "").replace("[EMPTY]", "").replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def _clean_claim(claim: str) -> str:
    text = re.sub(r"^\s*\[CONTINUE\]\s*", "", claim or "").strip()
    return re.sub(r"\s+", " ", text)


def _to_markdown_table(cols: list[str], rows: list[list[str]]) -> str:
    headers = [_clean_cell(c) or f"Col{i + 1}" for i, c in enumerate(cols)]
    n = len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * n) + " |"]
    for row in rows:
        cells = [_clean_cell(c) for c in row]
        cells = (cells + [""] * n)[:n]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def prepare_scitab(
    per_class: int = 50, seed: int = 42, raw_path: Path | None = None
) -> tuple[Path, Path]:
    raw_file = raw_path or (PROJECT_ROOT / "data/scitab_raw/sci_tab.json")
    if not raw_file.exists():
        raw_file.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading EMNLP 2023 SCITAB from {SCITAB_URL} ...")
        urllib.request.urlretrieve(SCITAB_URL, raw_file)

    rows = json.loads(raw_file.read_text(encoding="utf-8"))
    rng = random.Random(seed)

    # 过滤掉极少数 PDF 解析残片（如纯 "Table 4: ..." 标题或残缺引用）
    buckets: dict[str, list[dict]] = {"supports": [], "refutes": [], "not enough info": []}
    for r in rows:
        claim = _clean_claim(r.get("claim", ""))
        lbl = str(r.get("label", "")).strip().lower()
        if lbl not in buckets:
            continue
        if len(claim) < 35 or claim.startswith(("Table ", "Figure ", "201", "202")):
            continue
        r["_clean_claim"] = claim
        buckets[lbl].append(r)

    selected: list[dict] = []
    for lbl in ["supports", "refutes", "not enough info"]:
        pool = buckets[lbl]
        rng.shuffle(pool)
        # 优先按 paper_id 去重抽样，扩大覆盖论文面
        seen_papers: set[str] = set()
        picked: list[dict] = []
        for item in pool:
            if item["paper_id"] not in seen_papers:
                picked.append(item)
                seen_papers.add(item["paper_id"])
            if len(picked) >= per_class:
                break
        if len(picked) < per_class:
            rest = [x for x in pool if x not in picked]
            picked.extend(rest[: per_class - len(picked)])
        selected.extend(picked)

    corpus_dir = PROJECT_ROOT / "data/scitab_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for old in corpus_dir.glob("*.md"):
        old.unlink()

    written_docs: set[str] = set()
    eval_records: list[dict] = []
    for idx, item in enumerate(selected, 1):
        pid = re.sub(r"[^A-Za-z0-9_]+", "_", str(item["paper_id"]))
        tid = re.sub(r"[^A-Za-z0-9_]+", "_", str(item["table_id"]))
        doc_id = f"scitab_{pid}_t{tid}"

        if doc_id not in written_docs:
            md_table = _to_markdown_table(item["table_column_names"], item["table_content_values"])
            doc_md = (
                f"# {item['paper']} (arXiv:{item['paper_id']})\n\n"
                f"## {item['table_caption']}\n\n"
                f"Paper ID: `{item['paper_id']}` | Table ID: `{item['table_id']}`\n\n"
                f"{md_table}\n"
            )
            (corpus_dir / f"{doc_id}.md").write_text(doc_md, encoding="utf-8")
            written_docs.add(doc_id)

        cat, exp_status = LABEL_MAP[item["label"].strip().lower()]
        question = (
            f"[Paper {doc_id}] Verify this scientific claim against the paper table: "
            f'"{item["_clean_claim"]}". '
            f"Judge whether the table SUPPORTS (MATCH), REFUTES (CONFLICT), or provides NOT ENOUGH INFO (UNSUPPORTED)."
        )
        eval_records.append(
            {
                "id": f"scitab_{idx:03d}",
                "paper": doc_id,
                "category": cat,
                "question": question,
                "expected_status": exp_status,
                "expected_numbers": [],
                "expected_keywords": [],
                "expected_source": doc_id,
            }
        )

    eval_path = PROJECT_ROOT / "data/eval/scitab_eval.jsonl"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_records) + "\n", encoding="utf-8"
    )
    print(
        f"Prepared SCITAB: {len(eval_records)} balanced claims across {len(written_docs)} real arXiv tables -> {eval_path}"
    )
    return corpus_dir, eval_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw", type=str, default="")
    args = ap.parse_args()
    prepare_scitab(
        per_class=args.per_class, seed=args.seed, raw_path=Path(args.raw) if args.raw else None
    )
