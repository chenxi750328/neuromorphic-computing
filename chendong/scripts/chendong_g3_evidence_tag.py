"""G3 守口证据日 tag：跨进程 spell 断点盘/outbox 的日期后缀（如 20261009）。"""
from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path

_SPELL_HASH_PT = re.compile(r"^n0-answer-persistent-(\d{8})-seed0-e80-spell-hash\.pt$")


def resolve_g3_evidence_tag(root: Path | None = None) -> str:
    override = os.environ.get("G3_EVIDENCE_TAG", "").strip()
    if override:
        return override
    if root is None:
        root = Path(__file__).resolve().parents[2]
    body = root / "chendong/data/body"
    best: str | None = None
    for p in body.glob("n0-answer-persistent-*-seed0-e80-spell-hash.pt"):
        m = _SPELL_HASH_PT.match(p.name)
        if not m:
            continue
        tag = m.group(1)
        if best is None or tag > best:
            best = tag
    return best or date.today().strftime("%Y%m%d")


if __name__ == "__main__":
    print(resolve_g3_evidence_tag())
