#!/usr/bin/env python3
"""`chendong_n0_o1_compare_probe.py`（O1 并排对照五臂）直接单测守卫。

该脚本是真源 `完备类脑架构_N0规模实例_高级模型设计_V0.md` 第 6 条 O1 的落地件，
此前**无任何测试文件引用**。本文件卡死其**臂选择语义**（`_build` 哪些表走记分表 /
`_ewc_named` Fisher 剔除哪些表）与纯函数不变量（`split_stages` / `_idf_onehot`），
防重构时静默改掉「五臂到底各换了哪张表」。**不做训练**，只验结构。
"""
from __future__ import annotations

import pytest

import chendong_n0_o1_compare_probe as P
from chendong_exam_facts import _facts


def _setup():
    rows = _facts()
    first, second = P.split_stages(rows)
    vocab = P.compare_vocab(rows)
    return rows, first, second, vocab


# ---------- 纯函数 ----------

def test_split_stages_20_to_10_10_preserves_order() -> None:
    rows, first, second, _ = _setup()
    assert len(first) == 10 and len(second) == 10
    assert [r["id"] for r in first + second] == [r["id"] for r in rows]  # 顺序不丢
    assert first == rows[:10] and second == rows[10:]


def test_split_stages_non_20_raises_value_error() -> None:
    rows = _facts()
    with pytest.raises(ValueError):
        P.split_stages(rows[:19])
    with pytest.raises(ValueError):
        P.split_stages(rows + rows[:1])


def test_compare_vocab_builds_from_teach() -> None:
    rows, _, _, vocab = _setup()
    assert vocab.size > 0
    # 教句里出现的字都能取到 id（不抛）
    for ch in rows[0]["teach"]:
        vocab.id_of(ch)


def test_idf_onehot_shape_and_weights() -> None:
    rows, first, _, vocab = _setup()
    stage1, *_ = P._build(0, vocab, "baseline")
    dim = stage1.syn.weight.shape[0]
    x = P._idf_onehot(stage1, first[0]["teach"])
    assert tuple(x.shape) == (dim,)
    assert bool(x.sum() > 0)
    # 逐字权重可复算：x[i] 应等于「该字出现次数 × idf_by_id[i]」
    from collections import Counter
    cnt = Counter(first[0]["teach"])
    for ch, c in cnt.items():
        i = stage1.vocab.id_of(ch)
        assert float(x[i]) == pytest.approx(c * float(stage1.idf_by_id[i]))


def test_idf_onehot_empty_or_none_is_zeros() -> None:
    _, _, _, vocab = _setup()
    stage1, *_ = P._build(0, vocab, "baseline")
    for text in ("", None):
        x = P._idf_onehot(stage1, text)  # type: ignore[arg-type]
        assert bool((x == 0).all())


# ---------- `_build` 臂选择语义 ----------

def test_build_baseline_has_no_o1_and_full_adam_params() -> None:
    _, _, _, vocab = _setup()
    _, _, _, _, _, opt, o1, _ = P._build(0, vocab, "baseline")
    assert o1 is None
    assert sum(p.numel() for p in opt.param_groups[0]["params"]) > 1


def test_build_arm_selects_exactly_the_scoretable_tables() -> None:
    _, _, _, vocab = _setup()
    expect = {
        "o1_E": (True, False, False, False),
        "o1_10": (False, True, False, False),
        "o1_p": (False, False, True, False),
        "o1_all": (True, True, True, False),
        "o4": (True, True, True, True),
    }
    for arm, (es, er, ep, eh) in expect.items():
        _, _, _, _, _, _, o1, _ = P._build(0, vocab, arm)
        assert o1 is not None, arm
        assert (o1.e_syn is not None) == es, arm
        assert (o1.e_readout is not None) == er, arm
        assert (o1.e_prop is not None) == ep, arm
        assert (o1.e_halt is not None) == eh, arm


def test_build_local_arms_have_fewer_adam_params_than_baseline() -> None:
    _, _, _, vocab = _setup()
    _, _, _, _, _, opt_b, _, _ = P._build(0, vocab, "baseline")
    n_base = sum(p.numel() for p in opt_b.param_groups[0]["params"])
    for arm in ("o1_E", "o1_10", "o1_p", "o1_all"):
        _, _, _, _, _, opt, _, _ = P._build(0, vocab, arm)
        n = sum(p.numel() for p in opt.param_groups[0]["params"])
        assert n < n_base, arm


def test_build_o4_uses_placeholder_param() -> None:
    # o4 四张表全走记分表 -> 无待更新反传参数 -> 占位 1 元素参数（opt 句柄仍可持有）
    _, _, _, vocab = _setup()
    _, _, _, _, _, opt, o1, _ = P._build(0, vocab, "o4")
    assert o1 is not None and o1.e_halt is not None
    assert sum(p.numel() for p in opt.param_groups[0]["params"]) == 1


# ---------- `_ewc_named` Fisher 剔除语义 ----------

def test_ewc_named_baseline_keeps_all_tables() -> None:
    _, _, _, vocab = _setup()
    stage1, _, b10, b14, b15, _, _, _ = P._build(0, vocab, "baseline")
    named = P._ewc_named(stage1, b10, b14, b15, "baseline")
    assert {"b2a", "b10.fc.weight", "b10.fc.bias", "b14.Wp.weight"} <= set(named)


def test_ewc_named_pops_only_the_scoretable_tables() -> None:
    _, _, _, vocab = _setup()
    stage1, _, b10, b14, b15, _, _, _ = P._build(0, vocab, "baseline")
    full = set(P._ewc_named(stage1, b10, b14, b15, "baseline"))
    base = P._ewc_named(stage1, b10, b14, b15, "baseline")

    e = P._ewc_named(stage1, b10, b14, b15, "o1_E")
    assert full - set(e) == {"b2a"}

    t = P._ewc_named(stage1, b10, b14, b15, "o1_10")
    assert full - set(t) == {"b10.fc.weight", "b10.fc.bias"}

    p = P._ewc_named(stage1, b10, b14, b15, "o1_p")
    assert full - set(p) == {"b14.Wp.weight"}

    a = P._ewc_named(stage1, b10, b14, b15, "o1_all")
    assert full - set(a) == {"b2a", "b10.fc.weight", "b10.fc.bias", "b14.Wp.weight"}
    # 剩余仍含外层 Wh（o1_all 不换 halt）
    assert any(k.startswith("b15.Wh") for k in a)
    # _ewc_named 只读不改传入对象
    assert set(base) == full


def test_ewc_named_o4_not_popped_unreachable() -> None:
    # o4 的实际路径走 local_only（`_one` 里 o1 is not None -> 不调 `_fisher`），
    # 故本函数对 o4 的返回**不被使用**；此处仅记录当前行为，防止误读为「已按记分表剔除」。
    _, _, _, vocab = _setup()
    stage1, _, b10, b14, b15, _, _, _ = P._build(0, vocab, "baseline")
    assert set(P._ewc_named(stage1, b10, b14, b15, "o4")) == set(
        P._ewc_named(stage1, b10, b14, b15, "baseline")
    )
