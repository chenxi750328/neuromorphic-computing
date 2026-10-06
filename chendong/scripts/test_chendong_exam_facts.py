#!/usr/bin/env python3
"""20 事实考卷（exam-facts-v0）单测：考卷完整性 + 三臂语义。

`chendong_exam_facts.py` 是 N0 训练/门禁共享的考卷库（`chendong_n0_train.py` import
其 `_acc/_facts/_train`），却无专门测试——考卷被静默改坏会连带所有门禁失准。本测试
不训练、不依赖真网络（打桩 `encode_text` 与伪网），只锁：① 考卷结构（20 事实、label
0..19 唯一完备、真换问法）；② 三臂用到的 `_notes_guess` / `_acc` / `_train` 语义。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_exam_facts as cef

_SAVED: dict = {}


def _patch(obj, name, value) -> None:
    _SAVED.setdefault((id(obj), name), (obj, name, getattr(obj, name)))
    setattr(obj, name, value)


def _restore() -> None:
    for obj, name, old in _SAVED.values():
        setattr(obj, name, old)
    _SAVED.clear()


class _FakeNet:
    """伪网：可按答案表给出固定 argmax，记录 update 调用。"""

    def __init__(self, answer_for: dict[str, int] | None = None, n_cls: int = 20):
        self.answer_for = answer_for or {}
        self.n_cls = n_cls
        self._x = None
        self.updates: list[int] = []

    def eval(self):
        return self

    def train(self):
        return self

    def write(self, x):
        self._x = x

    def read(self):
        logits = torch.zeros(self.n_cls)
        if self._x is not None:
            logits[self.answer_for.get(str(self._x), 0)] = 1.0
        return logits

    def update(self, y, opt):
        self.updates.append(int(y.item()))
        return 0.123


# ---------- 考卷完整性 ----------

def test_sheet_has_twenty_facts_with_unique_complete_labels() -> None:
    rows = cef._facts()
    assert len(rows) == 20, f"考卷必须有 20 条事实，实测 {len(rows)}"
    labels = [int(r["label"]) for r in rows]
    assert len(set(labels)) == 20, "label 必须唯一"
    assert sorted(labels) == list(range(20)), "label 必须覆盖 0..19（20 类各一）"
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == 20, "id 必须唯一"


def test_every_fact_has_teach_exam_answer_and_is_a_real_rephrase() -> None:
    for r in cef._facts():
        for k in ("teach", "exam", "answer"):
            assert str(r.get(k) or "").strip(), f"{r['id']} 缺字段 {k}"
        assert r["exam"] != r["teach"], f"{r['id']} 的 exam 与 teach 一字不差——不是换问法"


# ---------- 三臂用到的函数语义 ----------

def test_notes_guess_picks_max_char_overlap() -> None:
    rows = [
        {"teach": "甲乙丙", "label": 3},
        {"teach": "丁", "label": 7},
    ]
    assert cef._notes_guess("甲乙", rows) == 3  # 与第 0 条重叠 2 字
    assert cef._notes_guess("丁", rows) == 7  # 与第 1 条重叠 1 字
    assert cef._notes_guess("毫无重叠", rows) == 3  # 全零重叠取首条（best 初值 0）


def test_acc_empty_rows_is_zero_without_touching_net() -> None:
    assert cef._acc(_FakeNet(), [], "exam", torch.device("cpu")) == 0.0


def test_acc_counts_hits_by_argmax() -> None:
    _patch(cef, "encode_text", lambda text, *a, **k: text)
    rows = [
        {"exam": "q0", "label": 5},
        {"exam": "q1", "label": 2},
        {"exam": "q2", "label": 2},
    ]
    net = _FakeNet(answer_for={"q0": 5, "q1": 2, "q2": 9})  # q2 答错
    assert cef._acc(net, rows, "exam", torch.device("cpu")) == 2 / 3


def test_train_calls_update_with_label_and_returns_loss() -> None:
    _patch(cef, "encode_text", lambda text, *a, **k: text)
    rows = [{"teach": "t0", "label": 4}, {"teach": "t1", "label": 1}]
    net = _FakeNet()
    last = cef._train(net, None, rows, "teach", torch.device("cpu"), epochs=2)
    assert net.updates == [4, 1, 4, 1], "两轮应各按行序 update 一次，标签取 label"
    assert last == 0.123, "返回最后一次 update 的损失"


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            finally:
                _restore()
    print("PASS test_chendong_exam_facts")
    return 0


try:
    import pytest

    @pytest.fixture(autouse=True)
    def _isolate():
        yield
        _restore()
except ImportError:
    pass


if __name__ == "__main__":
    sys.exit(main())
