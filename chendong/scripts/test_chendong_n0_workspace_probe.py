#!/usr/bin/env python3
"""`chendong_n0_workspace_probe.py`（设计稿第 16 条·可编程工作区）的不变量单测（推进面）。

该探针是备选 16 条里的一条、设计稿第 16 条引它，但**此前零单测**——公式里的
「N=4 / 写点 t=0,3 / 读 mean / α=0.5」若被重构静默改掉，文档与代码会脱节且无守卫。
本文件只锁**结构不变量与开关语义**（不跑真训练，避免慢测）：
`split_stages` 切分、`_ws` 开关、§16 语义常量、`_build` 确定性、`run_outer_loop` 的工作区管线。
"""
from __future__ import annotations

import pytest
import torch

import chendong_n0_workspace_probe as P
from s5_checkpoint import weight_digest
from s5_program_workspace import ProgrammableWorkspace


def test_split_stages_returns_the_first_and_second_ten_in_order() -> None:
    rows = [{"id": i} for i in range(20)]
    first, second = P.split_stages(rows)
    assert len(first) == 10 and len(second) == 10
    assert first == rows[:10]
    assert second == rows[10:]


def test_split_stages_rejects_anything_but_twenty() -> None:
    with pytest.raises(ValueError):
        P.split_stages([{}] * 19)
    with pytest.raises(ValueError):
        P.split_stages([{}] * 21)


def test_baseline_arm_has_no_workspace_but_ws_arm_does() -> None:
    assert P._ws(False) is None
    ws = P._ws(True)
    assert isinstance(ws, ProgrammableWorkspace)
    assert ws.n_reg == P.WS_N_REG == 4
    assert ws.d == 64


def test_design16_semantic_constants_are_frozen() -> None:
    # 设计稿第 16 条：N=4、写点 0/3、读 mean、α=0.5，8 拍、外层 6 步上限。
    assert P.WS_N_REG == 4
    assert P.WS_WRITE_TICKS == (0, 3)
    assert P.WS_ALPHA == 0.5
    assert P.T_STEPS == 8
    assert P.K_LOOP == 6
    assert P.EPOCHS == 8


def test_build_is_seed_deterministic() -> None:
    rows = P._facts()
    vocab = P.compare_vocab(rows)
    a = P._build(0, vocab)
    b = P._build(0, vocab)
    # 同种子：慢核与读出逐值同（可比 digest）。
    assert weight_digest(a[2]) == weight_digest(b[2])  # b10
    assert weight_digest(a[1]) == weight_digest(b[1])  # b6


def test_build_different_seed_gives_different_stage1() -> None:
    rows = P._facts()
    vocab = P.compare_vocab(rows)
    s1_0, *_ = P._build(0, vocab)
    s1_1, *_ = P._build(1, vocab)
    assert weight_digest(s1_0) != weight_digest(s1_1)


def test_hits_runs_with_and_without_workspace_and_stays_in_range() -> None:
    """未训练网两臂都能跑通 `_hits`（验证 `workspace`/`ws_read_alpha` 管线通）。"""
    rows = P._facts()
    first, _second = P.split_stages(rows)
    vocab = P.compare_vocab(rows)
    stage1, b6, b10, b14, b15, _opt, device = P._build(0, vocab)
    for use_ws in (False, True):
        n = P._hits(stage1, b6, b10, b14, b15, device, first, use_ws)
        assert isinstance(n, int)
        assert 0 <= n <= len(first)
