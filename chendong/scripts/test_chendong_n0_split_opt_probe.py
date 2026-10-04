#!/usr/bin/env python3
"""B10 独立优化器探针单测：守两臂定义 + 拆分支确实把 B10 摘出共享 Adam。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_n0_split_opt_probe as p
from chendong_exam_facts import _facts
from chendong_n0_ind_probe import compare_vocab


def test_arms_defined() -> None:
    names = {a[0] for a in p.ARMS}
    assert names == {"baseline", "b10_split"}
    assert len(p.SEEDS) == 3


def test_split_removes_b10_from_shared_opt() -> None:
    vocab = compare_vocab(_facts())

    _s1, _b6, b10_base, _b14, _b15, opt_base, b10_opt_base, _d = p._build_split(
        0, vocab, split=False
    )
    assert b10_opt_base is None
    base_ids = {id(x) for g in opt_base.param_groups for x in g["params"]}
    assert id(b10_base.fc.weight) in base_ids  # baseline：B10 在共享 Adam 里

    _s1, _b6, b10_split, _b14, _b15, opt_split, b10_opt_split, _d = p._build_split(
        0, vocab, split=True
    )
    assert b10_opt_split is not None
    split_ids = {id(x) for g in opt_split.param_groups for x in g["params"]}
    own_ids = {id(x) for g in b10_opt_split.param_groups for x in g["params"]}
    assert id(b10_split.fc.weight) not in split_ids  # 拆分支：B10 已不在共享里
    assert id(b10_split.fc.weight) in own_ids


if __name__ == "__main__":
    test_arms_defined()
    test_split_removes_b10_from_shared_opt()
    print("ok")
