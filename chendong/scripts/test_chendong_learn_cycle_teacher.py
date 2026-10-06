#!/usr/bin/env python3
"""learn_cycle 老师块单测：注入桩，不真问、不落 episode。老师 ≠ emit。"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_ask_teacher as ask
import chendong_learn_cycle as lc

_SAVED: dict = {}


def _patch(obj, name: str, value) -> None:
    _SAVED.setdefault((id(obj), name), (obj, name, getattr(obj, name)))
    setattr(obj, name, value)


def _restore() -> None:
    for obj, name, old in _SAVED.values():
        setattr(obj, name, old)
    _SAVED.clear()


def _stub(res: dict) -> None:
    _patch(ask, "ask_teacher", lambda *a, **k: res)
    _patch(ask, "record_ask", lambda *a, **k: {})  # 单测不写 ask-log/看板


def test_default_note_says_channel_not_wired() -> None:
    assert "未接" in lc.NOTE_NO_TEACHER
    assert "已接" in lc.NOTE_WITH_TEACHER


def test_teacher_block_records_digest_not_body() -> None:
    _stub(
        {
            "ok": True,
            "text": "收到",
            "text_len": 2,
            "route": {"chosen": "strata-qw-flash-next", "model": "qwen3.8-flash-next-q2_0"},
        }
    )
    blk = lc.teacher_block("只回两个字：收到")
    assert blk["asked"] is True and blk["ok"] is True
    assert blk["text_digest"] == hashlib.sha256("收到".encode("utf-8")).hexdigest()[:16]
    assert blk["text_len"] == 2
    assert "text" not in blk, "episode 里不落老师正文"
    assert blk["teacher_is_not_emit"] is True
    assert blk["route"]["chosen"] == "strata-qw-flash-next"


def test_teacher_block_survives_no_route() -> None:
    _stub({"ok": False, "reason": "no_route", "text": None, "route": {"chosen": "deepseek-api", "fallback": True}})
    blk = lc.teacher_block("问")
    assert blk["ok"] is False and blk["reason"] == "no_route"
    assert blk["text_digest"] is None and blk["text_len"] == 0


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            finally:
                _restore()  # 每个测试后还原，杜绝跨测试/跨模块残留
    print("PASS test_chendong_learn_cycle_teacher")
    return 0


try:  # pytest 收集时不走 main()，用 autouse fixture 同样每例还原
    import pytest

    @pytest.fixture(autouse=True)
    def _isolate_stubs():
        yield
        _restore()
except ImportError:
    pass


if __name__ == "__main__":
    sys.exit(main())
