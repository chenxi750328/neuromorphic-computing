"""board sheet 探针：结构锁，不跑整网。"""
from __future__ import annotations

from chendong_n0_board_sheet_probe import DEFAULT_ASKS, _slug, build_payload


def test_default_asks_count():
    assert len(DEFAULT_ASKS) == 5


def test_slug_shortens():
    s = _slug("n0-answer-persistent-20261009-seed0-e80-spell-hash.pt")
    assert "hash" in s


def test_build_payload_monkeypatch(monkeypatch):
    sheet = [{"label": 11, "teach": "一年有12个月", "exam": "一年有几个月", "answer": "12"}]

    def fake_ask(q, seed=0, ckpt="x.pt"):
        return {
            "question": q,
            "answer": "12" if "月" in q else "365",
            "on_sheet": q == "一年分成几个月",
            "hit": q == "一年分成几个月",
            "gold_answer": "12" if q == "一年分成几个月" else None,
            "checkpoint": ckpt,
        }

    monkeypatch.setattr("chendong_n0_board_sheet_probe._facts", lambda: sheet)
    monkeypatch.setattr("chendong_n0_board_sheet_probe.ask", fake_ask)
    payload = build_payload("fake.pt", ["一年分成几个月", "地球公转一圈大概多少天"])
    assert payload["summary"]["hits"] == 1
    assert payload["summary"]["off_sheet_wrong_shape"] == 0
    assert payload["checkpoint"] == "fake.pt"
