#!/usr/bin/env python3
"""只读：确认 G3 字表臂跨进程 phase2 证据（seed 分组 outbox）与阶段一盘在盘上成立。"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag

GROUPS: dict[str, tuple[int, ...]] = {
    "12": (1, 2),
    "34": (3, 4),
}


def _default_ckpt(tag: str, seed: int) -> str:
    return f"chendong/data/body/n0-answer-persistent-{tag}-seed{seed}-e80-spell.pt"


def _seed_row_ok(root: Path, tag: str, row: dict) -> dict:
    seed = row.get("seed")
    ckpt_rel = row.get("ckpt") or (_default_ckpt(tag, seed) if seed is not None else None)
    ckpt = root / ckpt_rel if ckpt_rel else None
    pt_ok = ckpt.is_file() if ckpt else False
    return {
        "seed": seed,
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


def build_payload(root: Path, tag: str, group: str) -> dict:
    expect = GROUPS[group]
    outbox = root / "chendong/data/outbox" / f"n0-answer-persistent-{tag}-seed{group}-e80-spell.json"
    blob = json.loads(outbox.read_text(encoding="utf-8")) if outbox.is_file() else {}
    rows = [_seed_row_ok(root, tag, r) for r in blob.get("seeds") or []]
    rows = [r for r in rows if r.get("seed") in expect]
    return {
        "schema": f"n0-char-seed{group}-breakpoint-confirm-v0",
        "official_gate": False,
        "note": f"推进面断点确认（字表 seed{expect[0]}/{expect[1]}）。不是 FAST-LIVE 过门声明。",
        "outbox": str(outbox.relative_to(root)) if outbox.is_file() else None,
        "seeds": rows,
        "confirmed": len(rows) == len(expect) and all(r["ok"] for r in rows),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }


def write_group(root: Path, tag: str, group: str) -> tuple[Path, bool]:
    payload = build_payload(root, tag, group)
    dest = root / "chendong/data/outbox" / f"n0-char-seed{group}-breakpoint-confirm-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest, payload["confirmed"]


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    tag = resolve_g3_evidence_tag(root)
    ok = True
    for group in GROUPS:
        dest, confirmed = write_group(root, tag, group)
        print(
            json.dumps(
                {"out": str(dest.relative_to(root)), "group": group, "confirmed": confirmed},
                ensure_ascii=False,
            )
        )
        ok = ok and confirmed
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
