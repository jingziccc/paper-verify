#!/usr/bin/env python3
"""下载并预处理 AllenAI SciFact (EMNLP 2020) 开放语料多论文科研主张核验数据集。"""

from __future__ import annotations

import argparse
import json
import random
import tarfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"

LABEL_MAP = {
    "SUPPORT": ("supports", "MATCH"),
    "CONTRADICT": ("refutes", "CONFLICT"),
    "NEI": ("not_enough_info", "UNSUPPORTED"),
}


def prepare_scifact(
    per_class: int = 30, distractors: int = 240, seed: int = 42, raw_dir: Path | None = None
) -> tuple[Path, Path]:
    raw_root = raw_dir or (PROJECT_ROOT / "data/scifact_raw")
    data_dir = raw_root / "data"
    if not (data_dir / "claims_dev.jsonl").exists():
        raw_root.mkdir(parents=True, exist_ok=True)
        tgz = raw_root / "data.tar.gz"
        print(f"Downloading AllenAI SciFact from {SCIFACT_URL} ...")
        urllib.request.urlretrieve(SCIFACT_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(raw_root)

    corpus_rows = [
        json.loads(line)
        for line in (data_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corpus_by_id = {str(r["doc_id"]): r for r in corpus_rows}
    claims = [
        json.loads(line)
        for line in (data_dir / "claims_dev.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    rng = random.Random(seed)
    buckets: dict[str, list[tuple[dict, str]]] = {"SUPPORT": [], "CONTRADICT": [], "NEI": []}
    for c in claims:
        ev = c.get("evidence") or {}
        if not ev:
            buckets["NEI"].append((c, ""))
        else:
            gold_doc = next(iter(ev.keys()))
            lbl = ev[gold_doc][0]["label"]
            if lbl in buckets:
                buckets[lbl].append((c, str(gold_doc)))

    selected: list[tuple[dict, str, str]] = []
    gold_doc_ids: set[str] = set()
    for lbl in ["SUPPORT", "CONTRADICT", "NEI"]:
        pool = buckets[lbl]
        rng.shuffle(pool)
        for c, gdoc in pool[:per_class]:
            selected.append((c, lbl, gdoc))
            if gdoc:
                gold_doc_ids.add(gdoc)
            for cid in c.get("cited_doc_ids", []):
                gold_doc_ids.add(str(cid))

    # 混入随机干扰科研论文摘要，构造真实 300 篇开放语料检索核验环境（无文档 ID 提示）
    other_ids = [did for did in corpus_by_id if did not in gold_doc_ids]
    rng.shuffle(other_ids)
    kept_ids = list(gold_doc_ids) + other_ids[: max(0, distractors - len(gold_doc_ids))]

    corpus_dir = PROJECT_ROOT / "data/scifact_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for old in corpus_dir.glob("*.md"):
        old.unlink()

    for did in kept_ids:
        doc = corpus_by_id.get(did)
        if not doc:
            continue
        abstract = "\n".join(f"- [S{i}] {s.strip()}" for i, s in enumerate(doc.get("abstract", [])))
        md = f"# {doc['title']} (SciFact Doc {did})\n\n## Abstract\n\n{abstract}\n"
        (corpus_dir / f"sf_{did}.md").write_text(md, encoding="utf-8")

    eval_records: list[dict] = []
    for idx, (c, lbl, gdoc) in enumerate(selected, 1):
        cat, exp_status = LABEL_MAP[lbl]
        question = (
            f'Verify this scientific claim against the literature corpus: "{c["claim"]}". '
            f"Judge whether the retrieved papers SUPPORTS (MATCH), REFUTES (CONFLICT), or provides NOT ENOUGH INFO (UNSUPPORTED)."
        )
        eval_records.append(
            {
                "id": f"scifact_{idx:03d}",
                "paper": f"sf_{gdoc}" if gdoc else "",
                "category": cat,
                "question": question,
                "expected_status": exp_status,
                "expected_numbers": [],
                "expected_keywords": [],
                "expected_source": f"sf_{gdoc}" if gdoc else "",
            }
        )

    eval_path = PROJECT_ROOT / "data/eval/scifact_eval.jsonl"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_records) + "\n", encoding="utf-8"
    )
    print(
        f"Prepared SciFact: {len(eval_records)} balanced open-corpus claims across {len(kept_ids)} scientific abstracts -> {eval_path}"
    )
    return corpus_dir, eval_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--distractors", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw", type=str, default="")
    args = ap.parse_args()
    prepare_scifact(
        per_class=args.per_class,
        distractors=args.distractors,
        seed=args.seed,
        raw_dir=Path(args.raw) if args.raw else None,
    )
