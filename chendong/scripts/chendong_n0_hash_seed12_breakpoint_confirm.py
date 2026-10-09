#!/usr/bin/env python3
"""只读：确认 G3 哈希臂 seed1/2 跨进程 phase2 证据与阶段一盘在盘上成立。"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path


def _seed_row_ok(root: Path, row: dict) -> dict:
    ckpt_rel = row.get("ckpt")
    ckpt = root / ckpt_rel if ckpt_rel else None
    pt_ok = ckpt.is_file() if ckpt else False
    return {
        "seed": row.get("seed"),
        "ckpt": ckpt_rel,
        "checkpoint_mtime": datetime.fromtimestamp(ckpt.stat().st_mtime).isoformat() if pt_ok else None,
        "exam_first": row.get("exam_first"),
        "exam_second": row.get("exam_second"),
        "retest_first": row.get("retest_first"),
        "FAST-LIVE": row.get("FAST-LIVE"),
        "matches_single_process_raw": row.get("matches_single_process_raw"),
        "replayed_first_ten": row.get("replayed_first_ten"),
        "ok": bool(
            pt_ok
            and row.get("matches_single_process_raw") is True
            and row.get("replayed_first_ten") is False
            and row.get("exam_first") is not None
            and row.get("exam_second") is not None
            and row.get("retest_first") is not None
        ),
    }


def build_payload(root: Path, tag: str) -> dict:
    outbox = root / "chendong/data/outbox" / f"n0-answer-persistent-{tag}-seed12-e80-spell-hash.json"
    blob = json.loads(outbox.read_text(encoding="utf-8")) if outbox.is_file() else {}
    rows = [_seed_row_ok(root, r) for r in blob.get("seeds") or []]
    rows = [r for r in rows if r.get("seed") in (1, 2)]
    return {
        "schema": "n0-hash-seed12-breakpoint-confirm-v0",
        "official_gate": False,
        "note": "推进面断点确认（哈希 seed1/2）。不是 FAST-LIVE 过门声明。",
        "outbox": str(outbox.relative_to(root)) if outbox.is_file() else None,
        "seeds": rows,
        "confirmed": len(rows) == 2 and all(r["ok"] for r in rows),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    tag = date.today().strftime("%Y%m%d")
    payload = build_payload(root, tag)
    dest = root / "chendong/data/outbox" / f"n0-hash-seed12-breakpoint-confirm-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root)), "confirmed": payload["confirmed"]}, ensure_ascii=False))
    return 0 if payload["confirmed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
