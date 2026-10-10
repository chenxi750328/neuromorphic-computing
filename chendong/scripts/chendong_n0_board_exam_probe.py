#!/usr/bin/env python3
"""20 事实考卷：官方考句/教句只读写字，不教学、不改盘。推进面，不是官方门。"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from chendong_exam_facts import _facts
from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_board_ask import ask, board_ckpt_load_meta
from chendong_n0_board_exam_compare import _exam_split
from chendong_n0_board_sheet_probe import _slug


def _probe_row(rec: dict, *, mode: str, ckpt: str, seed: int) -> dict:
    text = rec["exam"] if mode == "exam" else rec["teach"]
    out = ask(text, seed=seed, ckpt=ckpt)
    gold = rec["answer"]
    spelled = out.get("answer") or ""
    return {
        "fact_id": rec.get("id"),
        "label": int(rec["label"]),
        "mode": mode,
        "prompt": text,
        "gold": gold,
        "spelled": spelled,
        "exact": spelled == gold,
        "stop_reason": out.get("stop_reason"),
        "k_stop": out.get("k_stop"),
    }


def build_payload(ckpt: str, seed: int = 0) -> dict:
    facts = _facts()
    exam_rows = [_probe_row(r, mode="exam", ckpt=ckpt, seed=seed) for r in facts]
    teach_rows = [_probe_row(r, mode="teach", ckpt=ckpt, seed=seed) for r in facts]
    n = len(facts)

    def _rate(rows: list[dict]) -> float:
        return sum(1 for r in rows if r["exact"]) / n if n else 0.0

    return {
        "schema": "n0-board-exam-probe-v0",
        "has_neural_substrate": False,
        "official_gate": False,
        "note": "20 条官方事实：考句/教句各问一遍，整串相等算对。不是 FAST-LIVE 门。",
        "checkpoint": ckpt,
        "seed": seed,
        "n_facts": n,
        "exam_exact": _rate(exam_rows),
        "teach_exact": _rate(teach_rows),
        "exam_hits": sum(1 for r in exam_rows if r["exact"]),
        "teach_hits": sum(1 for r in teach_rows if r["exact"]),
        "exam_split": _exam_split(exam_rows),
        "load_meta": board_ckpt_load_meta(),
        "exam_rows": exam_rows,
        "teach_rows": teach_rows,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    tag = args.tag or resolve_g3_evidence_tag(root)
    payload = build_payload(args.ckpt, seed=args.seed)
    slug = _slug(args.ckpt)
    dest = (
        Path(args.out)
        if args.out
        else root / "chendong/data/outbox" / f"n0-board-exam-probe-{tag}-{slug}.json"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(dest.relative_to(root)),
                "exam_exact": payload["exam_exact"],
                "teach_exact": payload["teach_exact"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
