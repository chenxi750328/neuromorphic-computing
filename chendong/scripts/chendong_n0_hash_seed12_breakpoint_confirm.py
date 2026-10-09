#!/usr/bin/env python3
"""只读：确认 G3 哈希臂 seed1/2 跨进程 phase2 证据与阶段一盘在盘上成立。"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from chendong_n0_hash_seed_group_breakpoint_confirm import build_payload as _build_group
from chendong_n0_hash_seed_group_breakpoint_confirm import write_group


def build_payload(root: Path, tag: str) -> dict:
    return _build_group(root, tag, "12")


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    tag = date.today().strftime("%Y%m%d")
    dest, confirmed = write_group(root, tag, "12")
    print(json.dumps({"out": str(dest.relative_to(root)), "confirmed": confirmed}, ensure_ascii=False))
    return 0 if confirmed else 1


if __name__ == "__main__":
    raise SystemExit(main())

# re-export for tests
__all__ = ["build_payload"]
