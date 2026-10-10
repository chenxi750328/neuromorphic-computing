#!/usr/bin/env python3
"""看板旁路：固定问句列表只读提问，不教学、不改盘。推进面，不是官方门。"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from chendong_exam_facts import _facts
from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_board_ask import ask

DEFAULT_ASKS = [
    "半年几个月",
    "24个月几年",
    "一年分成几个月",
    "一年有几个月",
    "地球公转一圈大概多少天",
]


def _slug(ckpt: str) -> str:
    base = Path(ckpt).stem
    return re.sub(r"[^a-zA-Z0-9]+", "-", base).strip("-")[:80]


def build_payload(ckpt: str, asks: list[str], seed: int = 0) -> dict:
    facts = _facts()
    month_row = next((r for r in facts if "12个月" in r.get("teach", "")), None)
    results = [ask(q, seed=seed, ckpt=ckpt) for q in asks]
    on_sheet = [r for r in results if r.get("on_sheet")]
    hits = [r for r in results if r.get("hit")]
    return {
        "schema": "n0-board-sheet-probe-v0",
        "has_neural_substrate": False,
        "official_gate": False,
        "note": "看板只读提问。不写检查点、不教学。",
        "checkpoint": ckpt,
        "seed": seed,
        "sheet_month_fact": {
            "teach": None if month_row is None else month_row.get("teach"),
            "exam": None if month_row is None else month_row.get("exam"),
            "answer": None if month_row is None else month_row.get("answer"),
        },
        "asks": results,
        "summary": {
            "n_asks": len(results),
            "on_sheet": len(on_sheet),
            "hits": len(hits),
            "off_sheet_wrong_shape": sum(
                1 for r in results if not r.get("on_sheet") and r.get("answer") == "12"
            ),
        },
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="body 下 .pt 文件名")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None, help="YYYYMMDD，默认 G3 证据日")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    tag = args.tag or resolve_g3_evidence_tag(root)
    payload = build_payload(args.ckpt, DEFAULT_ASKS, seed=args.seed)
    slug = _slug(args.ckpt)
    dest = (
        Path(args.out)
        if args.out
        else root / "chendong/data/outbox" / f"n0-board-sheet-probe-{tag}-{slug}.json"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root)), "summary": payload["summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
