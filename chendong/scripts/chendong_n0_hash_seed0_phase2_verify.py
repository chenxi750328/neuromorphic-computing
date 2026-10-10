#!/usr/bin/env python3
"""只读：从哈希 seed0 阶段一盘重跑 continue_answer_phase2，与 outbox 三数对照。

不存盘、不改 .pt mtime。推进面断点验收，不是 FAST-LIVE 过门。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag

import torch

from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import continue_answer_phase2
from s5_vocab import build_vocab


def build_payload(root: Path, tag: str, seed: int = 0) -> dict:
    ckpt = root / "chendong/data/body" / f"n0-answer-persistent-{tag}-seed{seed}-e80-spell-hash.pt"
    outbox = root / "chendong/data/outbox" / f"n0-answer-persistent-{tag}-seed{seed}-e80-spell-hash.json"
    disk = json.loads(outbox.read_text(encoding="utf-8")) if outbox.is_file() else {}
    if not ckpt.is_file():
        return {"verified": False, "error": "missing_ckpt"}
    mtime_before = ckpt.stat().st_mtime
    rows = _facts()
    first, second = rows[:10], rows[10:]
    vocab = build_vocab([r["teach"] for r in rows])
    resume = torch.load(ckpt, map_location="cpu", weights_only=False)
    if resume.get("phase_done") != 1:
        return {"verified": False, "error": "not_phase1_bundle"}
    p2 = continue_answer_phase2(resume, vocab, first, second)
    mtime_ok = ckpt.stat().st_mtime == mtime_before
    keys = ("exam_first", "exam_second", "retest_first")
    recomputed = {k: p2[k] for k in keys}
    on_disk = {k: disk.get(k) for k in keys}
    scores_match = all(
        isinstance(on_disk[k], (int, float))
        and abs(float(recomputed[k]) - float(on_disk[k])) < 1e-6
        for k in keys
    )
    return {
        "schema": "n0-hash-seed0-phase2-verify-v0",
        "seed": seed,
        "official_gate": False,
        "note": "推进面：continue_answer_phase2 可复现，不覆盖阶段一盘。不是过门声明。",
        "checkpoint_body": str(ckpt.relative_to(root)),
        "outbox": str(outbox.relative_to(root)) if outbox.is_file() else None,
        "recomputed": recomputed,
        "on_disk": on_disk,
        "replayed_first_ten": p2.get("replayed_first_ten"),
        "FAST-LIVE_recomputed": (p2.get("six_checks") or {}).get("FAST-LIVE"),
        "FAST-LIVE_on_disk": disk.get("FAST-LIVE"),
        "phase1_mtime_unchanged": mtime_ok,
        "scores_match": scores_match,
        "verified": bool(scores_match and mtime_ok and p2.get("replayed_first_ten") is False),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    tag = args.tag or resolve_g3_evidence_tag(root)
    seed = args.seed
    payload = build_payload(root, tag, seed)
    dest = root / "chendong/data/outbox" / f"n0-hash-seed{seed}-phase2-verify-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root)), "verified": payload.get("verified")}, ensure_ascii=False))
    return 0 if payload.get("verified") else 1


if __name__ == "__main__":
    raise SystemExit(main())
