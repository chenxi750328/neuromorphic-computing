#!/usr/bin/env python3
"""哈希臂五种子：20 考句看板旁路只读汇总（不训练）。"""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import chendong_n0_board_ask as board_ask
from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_board_exam_compare import _exam_split
from chendong_n0_board_exam_probe import build_payload


def build_fiveseed(tag: str, seeds: tuple[int, ...] = (0, 1, 2, 3, 4)) -> dict:
    summaries: list[dict] = []
    for s in seeds:
        board_ask._CACHE = None
        ckpt = f"n0-answer-persistent-{tag}-seed{s}-e80-spell-hash.pt"
        blob = build_payload(ckpt, seed=s)
        summaries.append(
            {
                "seed": s,
                "checkpoint": ckpt,
                "exam_exact": blob["exam_exact"],
                "teach_exact": blob["teach_exact"],
                "exam_hits": blob["exam_hits"],
                "teach_hits": blob["teach_hits"],
                "exam_split": _exam_split(blob["exam_rows"]),
            }
        )
    exam_rates = [x["exam_exact"] for x in summaries]
    second_rates = [
        x["exam_split"]["second10_rate"]
        for x in summaries
        if x.get("exam_split", {}).get("second10_rate") is not None
    ]
    teach_rates = [x["teach_exact"] for x in summaries]
    return {
        "schema": "n0-board-exam-probe-hash-5seed-v0",
        "official_gate": False,
        "has_neural_substrate": False,
        "note": "写字旁路 20 考句/教句，不是训练路径 FAST-LIVE 门。",
        "arm": "hash",
        "tag": tag,
        "seeds": summaries,
        "mean_exam_exact": round(statistics.mean(exam_rates), 4) if exam_rates else None,
        "mean_teach_exact": round(statistics.mean(teach_rates), 4) if teach_rates else None,
        "mean_second10_exam_rate": round(statistics.mean(second_rates), 4) if second_rates else None,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    tag = resolve_g3_evidence_tag(root)
    payload = build_fiveseed(tag)
    dest = root / "chendong/data/outbox" / f"n0-board-exam-probe-{tag}-hash-5seed.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"out": str(dest.relative_to(root)), "mean_exam_exact": payload["mean_exam_exact"]},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
