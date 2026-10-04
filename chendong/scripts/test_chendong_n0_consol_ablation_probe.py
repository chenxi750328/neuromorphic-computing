#!/usr/bin/env python3
"""句后整理消融探针单测：守两臂定义 + 整理开关确实切断了 consolidate_sentence 调用。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_n0_consol_ablation_probe as p
from chendong_exam_facts import _facts
from chendong_n0_ind_probe import compare_vocab


def test_arms_defined() -> None:
    names = {a[0] for a in p.ARMS}
    assert names == {"baseline", "noconsol"}
    assert len(p.SEEDS) == 3


def test_consolidate_toggle_calls(monkeypatch) -> None:
    calls = {"n": 0}
    monkeypatch.setattr(
        p, "consolidate_sentence", lambda *a, **k: calls.__setitem__("n", calls["n"] + 1)
    )
    monkeypatch.setattr(p, "EPOCHS", 1)

    rows = _facts()[:1]
    vocab = compare_vocab(_facts())
    stage1, b6, b10, b14, b15, opt, device, _ih, _io = p._build(0, vocab, use_ind=False)

    p._teach(stage1, b6, b10, b14, b15, opt, device, rows, None, True)
    assert calls["n"] == 1, calls

    calls["n"] = 0
    p._teach(stage1, b6, b10, b14, b15, opt, device, rows, None, False)
    assert calls["n"] == 0, calls


if __name__ == "__main__":
    test_arms_defined()
    print("ok")
