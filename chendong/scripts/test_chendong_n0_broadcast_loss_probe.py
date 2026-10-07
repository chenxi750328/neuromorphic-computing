#!/usr/bin/env python3
"""`chendong_n0_broadcast_loss_probe.py`（黑板广播丢失事实诊断）直接单测守卫。

该探针此前**无任何测试文件引用**，其结论（前端 v64 分离好、黑板广播把事实抹平）
被写在脚本 docstring 并作为诊断依据。本文件卡死：`_cos` 性质、`RecordingBoard`
「每次广播恰记一条最高分亮槽（空板记零）」这一**探针前提**，以及 `main()` 复现
docstring 记载的定性主张（v64 跨事实分离 >> 广播跨事实分离）。ckpt 缺失则跳过 main 用例。
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

import chendong_n0_broadcast_loss_probe as P
from _paths import DATA

CKPT_PATH = DATA / "body" / P.CKPT


# ---------- `_cos` ----------

def test_cos_basic_properties() -> None:
    assert P._cos(torch.ones(10), torch.ones(10)) == pytest.approx(1.0)
    assert P._cos(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])) == pytest.approx(0.0)
    assert P._cos(torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0])) == pytest.approx(-1.0)


def test_cos_scale_invariant_and_accepts_2d() -> None:
    a = torch.randn(8)
    assert P._cos(a, a * 7.5) == pytest.approx(1.0, abs=1e-5)
    # 2-D 输入会 flatten
    m = torch.eye(4)
    assert P._cos(m, m) == pytest.approx(1.0)


# ---------- `RecordingBoard`：探针前提 ----------

def test_recording_board_empty_appends_zeros64() -> None:
    bb = P.RecordingBoard()
    out = bb.broadcast64()
    assert tuple(out.shape) == (64,)
    assert bool((out == 0).all())
    assert len(bb.top_slots) == 1
    assert tuple(bb.top_slots[0].shape) == (64,)
    assert bool((bb.top_slots[0] == 0).all())


def test_recording_board_appends_one_entry_per_broadcast() -> None:
    bb = P.RecordingBoard()
    for _ in range(3):
        bb.broadcast64()
    assert len(bb.top_slots) == 3


def test_recording_board_top_slot_is_highest_score_active() -> None:
    bb = P.RecordingBoard()
    bb.slot_vec[0, :64] = torch.ones(64)
    bb.slot_score[0] = 0.3
    bb.slot_active[0] = True
    bb.slot_vec[5, :64] = torch.full((64,), 2.0)
    bb.slot_score[5] = 0.9
    bb.slot_active[5] = True
    out = bb.broadcast64()
    # 记录的是最高分亮槽 (slot5=2.0)，而非加权和
    assert bool((bb.top_slots[0] == 2.0).all())
    # 广播本身是多槽按分加权求和，故与「最高分亮槽」不同（探针要比较的对象）
    assert not torch.allclose(out, bb.top_slots[0])
    # 非活跃的高分槽不参与
    bb2 = P.RecordingBoard()
    bb2.slot_vec[7, :64] = torch.full((64,), 3.0)
    bb2.slot_score[7] = 999.0
    bb2.slot_active[7] = False
    bb2.slot_vec[1, :64] = torch.full((64,), 1.0)
    bb2.slot_score[1] = 0.1
    bb2.slot_active[1] = True
    bb2.broadcast64()
    assert bool((bb2.top_slots[0] == 1.0).all())


def test_recording_board_does_not_alias_board_state() -> None:
    # 记录的是 detach().clone()，改槽后旧记录不变
    bb = P.RecordingBoard()
    bb.slot_vec[2, :64] = torch.ones(64)
    bb.slot_score[2] = 0.5
    bb.slot_active[2] = True
    bb.broadcast64()
    snap = bb.top_slots[0].clone()
    bb.slot_vec[2, :64] = torch.zeros(64)
    assert torch.equal(bb.top_slots[0], snap)


# ---------- `main()` 复现 docstring 定性主张 ----------

@pytest.mark.skipif(not CKPT_PATH.is_file(), reason=f"缺少检查点 {P.CKPT}")
def test_main_reproduces_doc_qualitative_claims(capsys) -> None:
    assert P.main() == 0
    out = capsys.readouterr().out

    def parse(tag: str) -> tuple[float, float, int]:
        m = re.search(rf"{tag}.*?同事实 ([\d.]+) \| 跨事实 ([\d.]+).*?最近邻命中 (\d+)/20", out)
        assert m, f"未解析到 {tag} 行：\n{out}"
        return float(m.group(1)), float(m.group(2)), int(m.group(3))

    v_same, v_cross, v_hit = parse("v64 前端电流")
    r_same, r_cross, r_hit = parse("r64 黑板广播")

    # 前端 v64：同事实明显高于跨事实（分离好）
    assert v_same > v_cross
    assert v_same - v_cross > 0.3
    # 广播：跨事实被抬高（事实被抹平）→ 分离差远小于前端
    assert r_cross > v_cross
    assert (v_same - v_cross) > (r_same - r_cross)
    # 最近邻命中：广播丢事实 → 不高于前端
    assert v_hit >= r_hit
