#!/usr/bin/env python3
"""只读：确认 G3 文案断点（哈希 seed0 只载入阶段一盘、已跑 phase2）在盘上成立。"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag


def build_payload(root: Path, tag: str) -> dict:
    body = root / "chendong/data/body" / f"n0-answer-persistent-{tag}-seed0-e80-spell-hash.pt"
    outbox = root / "chendong/data/outbox" / f"n0-answer-persistent-{tag}-seed0-e80-spell-hash.json"
    blob = json.loads(outbox.read_text(encoding="utf-8")) if outbox.is_file() else {}
    knobs = blob.get("knobs") or {}
    pt_ok = body.is_file()
    phase1_only_load = knobs.get("phase1_ckpt") == str(body.relative_to(root))
    return {
        "schema": "n0-hash-seed0-breakpoint-confirm-v0",
        "official_gate": False,
        "note": "推进面断点确认。不是 FAST-LIVE 过门声明。",
        "checkpoint_body": str(body.relative_to(root)) if pt_ok else None,
        "checkpoint_mtime": datetime.fromtimestamp(body.stat().st_mtime).isoformat() if pt_ok else None,
        "outbox": str(outbox.relative_to(root)) if outbox.is_file() else None,
        "phase1_only_load": phase1_only_load,
        "exam_first": blob.get("exam_first"),
        "exam_second": blob.get("exam_second"),
        "retest_first": blob.get("retest_first"),
        "FAST-LIVE": blob.get("FAST-LIVE"),
        "confirmed": bool(pt_ok and outbox.is_file() and phase1_only_load),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    tag = resolve_g3_evidence_tag(root)
    payload = build_payload(root, tag)
    dest = root / "chendong/data/outbox" / f"n0-hash-seed0-breakpoint-confirm-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root)), "confirmed": payload["confirmed"]}, ensure_ascii=False))
    return 0 if payload["confirmed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
