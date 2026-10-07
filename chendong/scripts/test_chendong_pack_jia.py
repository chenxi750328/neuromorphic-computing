#!/usr/bin/env python3
"""`chendong_pack_jia.py`（包甲·三臂 A/B/C + 不会忘对照）直接单测守卫。

该脚本是设计稿 `N0架构与训练_高级模型设计_V0.md` 点名的**「四个核心文件」之一**，
被反复引用却**此前无任何测试文件引用**。本文件卡死：
- `_acc_fast` 空行归零、返回比例 ∈[0,1]；
- `_teach_fast` epochs=0 不改快层、epochs≥1 真改（快层只是局部槽更新，不动慢核）；
- `main()` payload 结构与边界语义（schema / `has_neural_substrate=false` / 三臂齐全 /
  B `slow_frozen=true` / `b_beats_a_on_retest` 与 arms 自洽 / ceilings 三栏 kind /
  notes `touched_weights=false` / 边界文案），以及 `first_run_dense_fast` 的 prev 合并语义。

**安全**：所有 `main()` 用例把 `OUT` `monkeypatch` 到 `tmp_path`，**绝不覆盖官方证据**
`chendong/data/outbox/pack-jia-latest.json`。种子固定 0，故可断言确定性。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

import chendong_pack_jia as PJ
from chendong_exam_facts import _facts
from s5_encode import encode_text
from s5_slow_fast import SlowFast

DEV = torch.device("cpu")


def _net() -> SlowFast:
    torch.manual_seed(0)
    return SlowFast(n_cls=20)


# ---------- `_acc_fast` ----------

def test_acc_fast_empty_rows_returns_zero() -> None:
    assert PJ._acc_fast(_net(), [], "exam", DEV) == 0.0


def test_acc_fast_is_fraction_in_unit_range() -> None:
    rows = _facts()
    net = _net()
    PJ._teach_fast(net, rows[:10], "teach", DEV, 4)
    a = PJ._acc_fast(net, rows[:10], "exam", DEV)
    assert 0.0 <= a <= 1.0
    assert a == round(a * 10) / 10  # 10 题 → 0.1 的整数倍


# ---------- `_teach_fast` ----------

def test_teach_fast_zero_epochs_leaves_net_unchanged() -> None:
    rows = _facts()
    net = _net()
    net.write(encode_text(rows[0]["teach"], 128, DEV))
    before = net.read().clone()
    PJ._teach_fast(net, rows[:3], "teach", DEV, 0)
    net.write(encode_text(rows[0]["teach"], 128, DEV))
    assert torch.allclose(before, net.read())


def test_teach_fast_changes_readout_and_is_finite() -> None:
    rows = _facts()
    net = _net()
    net.write(encode_text(rows[0]["teach"], 128, DEV))
    before = net.read().clone()
    PJ._teach_fast(net, rows[:2], "teach", DEV, 1)
    net.write(encode_text(rows[0]["teach"], 128, DEV))
    after = net.read()
    assert bool(torch.isfinite(after).all())
    assert not torch.allclose(before, after)


# ---------- `main()` payload ----------

def _run_main(monkeypatch, out: Path) -> dict:
    monkeypatch.setattr(PJ, "OUT", out)
    rc = PJ.main()
    assert rc == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_main_payload_structure_and_boundaries(monkeypatch, tmp_path: Path) -> None:
    d = _run_main(monkeypatch, tmp_path / "pack-jia.json")
    assert d["schema"] == "chendong-pack-jia-v0"
    assert d["ok"] is True
    # 底线：不翻神经基底
    assert d["has_neural_substrate"] is False
    # 三臂齐全
    assert set(d["arms"].keys()) == {"A_bptt", "B_slow_fast", "C_fast_only"}
    # B 臂声明慢核已冻
    assert d["arms"]["B_slow_fast"]["slow_frozen"] is True
    # 三臂三数均在 [0,1]
    for arm in d["arms"].values():
        for k in ("exam_first", "exam_second", "retest_first"):
            assert 0.0 <= arm[k] <= 1.0
    # b_beats_a 与 arms 自洽（不许自相矛盾）
    assert d["b_beats_a_on_retest"] == (
        d["arms"]["B_slow_fast"]["retest_first"] > d["arms"]["A_bptt"]["retest_first"]
    )
    # ceilings 三栏 + 语义
    assert set(d["ceilings"].keys()) == {"notes", "joint_bptt", "replay_bptt"}
    assert d["ceilings"]["notes"]["kind"] == "non-neural-retrieval"
    assert d["ceilings"]["notes"]["touched_weights"] is False
    # 边界文案必须在（ceilings 不是过门 / 不许回放刷分 / 不翻基底）
    assert "不会忘对照" in d["note"]
    assert "回放刷分" in d["note"]
    assert "不翻基底" in d["note"]
    assert d["fast_update"] == "episode-slots"
    assert d["encode"] == "char-ngram"


def test_main_is_deterministic_under_seed0(monkeypatch, tmp_path: Path) -> None:
    d1 = _run_main(monkeypatch, tmp_path / "a.json")
    d2 = _run_main(monkeypatch, tmp_path / "b.json")
    assert d1["arms"] == d2["arms"]
    assert d1["ceilings"] == d2["ceilings"]


def test_main_inherits_first_run_when_fast_update_not_sparse(monkeypatch, tmp_path: Path) -> None:
    out = tmp_path / "c.json"
    out.write_text(
        json.dumps({"fast_update": "episode-slots", "arms": {"marker": True}}), encoding="utf-8"
    )
    d = _run_main(monkeypatch, out)
    assert d["first_run_dense_fast"] == {"marker": True}


def test_main_does_not_inherit_for_sparse_target_class(monkeypatch, tmp_path: Path) -> None:
    out = tmp_path / "d.json"
    out.write_text(
        json.dumps({"fast_update": "sparse-target-class", "arms": {"marker": True}}),
        encoding="utf-8",
    )
    d = _run_main(monkeypatch, out)
    assert d["first_run_dense_fast"] is None
