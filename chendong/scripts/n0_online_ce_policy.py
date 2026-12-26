"""N0 训练 · O8（每拍 CE）vs 整句 CE · 总裁裁示机读开关。

真源：`chendong/config/n0-o8-merge-policy-v0.json`
环境：`N0_ONLINE_CE` = 1|0|true|false|o8|sentence
默认：O8 开（online_ce=True），整句版保留为对照（设 env=0）。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_POLICY_PATH = Path(__file__).resolve().parent.parent / "config" / "n0-o8-merge-policy-v0.json"


def resolve_online_ce(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("N0_ONLINE_CE", "").strip().lower()
    if raw in ("0", "false", "no", "sentence", "off"):
        return False
    if raw in ("1", "true", "yes", "o8", "on"):
        return True
    if _POLICY_PATH.is_file():
        try:
            data = json.loads(_POLICY_PATH.read_text(encoding="utf-8"))
            return bool(data.get("onlineCeDefault", True))
        except (json.JSONDecodeError, OSError):
            pass
    return True
