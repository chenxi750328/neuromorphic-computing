#!/usr/bin/env python3
"""只读：确认 G3 字表臂 seed0 跨进程 phase2 证据与阶段一盘在盘上成立。"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag


def build_payload(root: Path, tag: str) -> dict:
    body = root / "chendong/data/body" / f"n0-answer-persistent-{tag}-seed0-e80-spell.pt"
    outbox = root / "chendong/data/outbox" / f"n0-answer-persistent-{tag}-seed0-e80-spell.json"
    blob = json.loads(outbox.read_text(encoding="utf-8")) if outbox.is_file() else {}
    knobs = blob.get("knobs") or {}
    pt_ok = body.is_file()
    rel = str(body.relative_to(root)) if pt_ok else None
    declared = knobs.get("phase1_ckpt")
    if declared is not None:
        phase1_only_load = declared == rel
        legacy_outbox = False
    else:
        phase1_only_load = pt_ok
        legacy_outbox = True
    return {
        "schema": "n0-char-seed0-breakpoint-confirm-v0",
        "official_gate": False,
        "note": "推进面断点确认（字表 seed0）。不是 FAST-LIVE 过门声明。",
        "checkpoint_body": rel,
        "checkpoint_mtime": datetime.fromtimestamp(body.stat().st_mtime).isoformat() if pt_ok else None,
        "outbox": str(outbox.relative_to(root)) if outbox.is_file() else None,
        "phase1_only_load": phase1_only_load,
        "legacy_outbox_no_phase1_ckpt": legacy_outbox,
        "exam_first": blob.get("exam_first"),
        "exam_second": blob.get("exam_second"),
        "retest_first": blob.get("retest_first"),
        "FAST-LIVE": blob.get("FAST-LIVE"),
        "confirmed": bool(
            pt_ok
            and outbox.is_file()
            and phase1_only_load
            and blob.get("exam_first") is not None
            and blob.get("exam_second") is not None
            and blob.get("retest_first") is not None
        ),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    tag = resolve_g3_evidence_tag(root)
    payload = build_payload(root, tag)
    dest = root / "chendong/data/outbox" / f"n0-char-seed0-breakpoint-confirm-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root)), "confirmed": payload["confirmed"]}, ensure_ascii=False))
    return 0 if payload["confirmed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
