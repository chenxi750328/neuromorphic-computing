#!/usr/bin/env python3
"""从当日 per-seed board exam probe JSON 汇总五种子（不重跑 ask / hydration）。"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_board_exam_compare import _exam_split


def _probe_path(outbox: Path, tag: str, seed: int, arm: str) -> Path:
    tail = "-hash" if arm == "hash" else ""
    slug = f"n0-answer-persistent-{tag}-seed{seed}-e80-spell{tail}"
    return outbox / f"n0-board-exam-probe-{tag}-{slug}.json"


def _ckpt_name(tag: str, seed: int, arm: str) -> str:
    tail = "-hash" if arm == "hash" else ""
    return f"n0-answer-persistent-{tag}-seed{seed}-e80-spell{tail}.pt"


def build_fiveseed_from_probes(
    tag: str,
    arm: str,
    outbox: Path,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict | None:
    summaries: list[dict] = []
    for s in seeds:
        path = _probe_path(outbox, tag, s, arm)
        if not path.is_file():
            return None
        blob = json.loads(path.read_text(encoding="utf-8"))
        split = blob.get("exam_split")
        if not split and blob.get("exam_rows"):
            split = _exam_split(blob["exam_rows"])
        summaries.append(
            {
                "seed": s,
                "checkpoint": _ckpt_name(tag, s, arm),
                "exam_exact": blob["exam_exact"],
                "teach_exact": blob["teach_exact"],
                "exam_hits": blob["exam_hits"],
                "teach_hits": blob["teach_hits"],
                "exam_split": split,
            }
        )
    exam_rates = [x["exam_exact"] for x in summaries]
    second_rates = [
        x["exam_split"]["second10_rate"]
        for x in summaries
        if x.get("exam_split", {}).get("second10_rate") is not None
    ]
    teach_rates = [x["teach_exact"] for x in summaries]
    schema = (
        "n0-board-exam-probe-hash-5seed-v0"
        if arm == "hash"
        else "n0-board-exam-probe-char-5seed-v0"
    )
    return {
        "schema": schema,
        "official_gate": False,
        "has_neural_substrate": False,
        "note": (
            "写字旁路 20 考句/教句，不是训练路径 FAST-LIVE 门。"
            "本文件由 per-seed probe 汇总，避免重复 hydration。"
        ),
        "aggregated_from_per_seed_probes": True,
        "arm": arm,
        "tag": tag,
        "seeds": summaries,
        "mean_exam_exact": round(statistics.mean(exam_rates), 4) if exam_rates else None,
        "mean_teach_exact": round(statistics.mean(teach_rates), 4) if teach_rates else None,
        "mean_second10_exam_rate": round(statistics.mean(second_rates), 4) if second_rates else None,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default=None)
    p.add_argument("--arm", choices=("hash", "char", "both"), default="both")
    p.add_argument(
        "--optional",
        action="store_true",
        help="若 per-seed probe 不齐则 exit 0 并打印 skip（day_regress 用）",
    )
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    tag = args.tag or resolve_g3_evidence_tag(root)
    outbox = root / "chendong/data/outbox"
    arms = ("hash", "char") if args.arm == "both" else (args.arm,)
    outs: list[str] = []
    for arm in arms:
        payload = build_fiveseed_from_probes(tag, arm, outbox)
        if payload is None:
            msg = {"arm": arm, "skip": True, "reason": "missing per-seed probe files"}
            print(json.dumps(msg, ensure_ascii=False))
            if args.optional:
                return 0
            return 1
        dest = outbox / f"n0-board-exam-probe-{tag}-{arm}-5seed.json"
        dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        outs.append(str(dest.relative_to(root)))
    print(json.dumps({"out": outs, "tag": tag}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
