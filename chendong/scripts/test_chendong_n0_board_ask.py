"""看板提问只走考试前向，答案是网写出的字串，不改检查点。"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")

import chendong_n0_board_ask as askmod
from _paths import DATA


def test_known_exam_question_returns_a_spelled_answer_and_does_not_write() -> None:
    path = DATA / "body" / askmod.CKPT_NAME
    before = path.stat().st_mtime_ns
    seen = {}
    real = askmod.run_outer_loop

    def wrapped(*args, **kwargs):
        seen["teach"] = kwargs.get("teach")
        seen["y"] = kwargs.get("y")
        seen["head"] = kwargs.get("answer_head")
        return real(*args, **kwargs)

    askmod.run_outer_loop = wrapped
    try:
        got = askmod.ask("一年分成几个月")
    finally:
        askmod.run_outer_loop = real
    assert seen["teach"] is False
    assert seen["y"] is None
    assert seen["head"] is not None
    assert got["teach"] is False
    assert got["on_sheet"] is True
    assert got["gold_label"] == 4
    assert got["gold_answer"] == "12"
    assert isinstance(got["answer"], str)
    assert "pred" not in got
    assert path.stat().st_mtime_ns == before


def test_off_sheet_question_still_returns_a_spelled_answer() -> None:
    got = askmod.ask("这句不在考卷上")
    assert got["on_sheet"] is False
    assert got["gold_answer"] is None
    assert isinstance(got["answer"], str)
    assert "pred" not in got
    assert got["teach"] is False


def test_exam_sheet_is_the_board_facts_contract() -> None:
    # 看板 GET /api/facts 直接返回 exam_sheet()：20 条、每条约 {label,exam,answer}、label 升序唯一。
    sheet = askmod.exam_sheet()
    assert len(sheet) == 20
    for row in sheet:
        assert set(row.keys()) == {"label", "exam", "answer"}
        assert isinstance(row["label"], int)
        assert isinstance(row["exam"], str) and row["exam"]
        assert isinstance(row["answer"], str) and row["answer"]
    labels = [r["label"] for r in sheet]
    assert labels == sorted(labels)
    assert len(set(labels)) == 20


if __name__ == "__main__":
    test_known_exam_question_returns_a_spelled_answer_and_does_not_write()
    test_off_sheet_question_still_returns_a_spelled_answer()
    test_exam_sheet_is_the_board_facts_contract()
    print("PASS")
