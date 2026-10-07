#!/usr/bin/env python3
"""陈东契约一致性守卫（质量活动 §2.2 跨维度一致性 / §4R 单一真源）。

盘上有两处「已声明但无人机械校验」的契约，本文件把它们接上守卫，防**双真源漂移**：

1. `config/chendong-learn-config.json`
   - `pipeline.examFacts`  ←→  `chendong_exam_facts.FACTS`
   - `subjectScale.interface` ←→ `chendong_s5_via_interface.IFACE` / `chendong_s5_small_readout.IFACE`
2. `config/chendong-s5-interface.json`（冻结契约，`frozenAt`）
   - `persist.ckpt` ←→ `chendong_s5_via_interface.DEFAULT_CKPT`
   - `forbidden` 底线清单必须含 4 条红线
   - 经接口打枪产出的 payload 必须带底线字段（`has_neural_substrate=false` / `not_27b` / `not_mnist_266`）

任一漂移 → 本守卫红，强制「改代码就同步真源声明」（或反之），不再靠人肉记忆。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import chendong_exam_facts as EF
import chendong_s5_small_readout as SR
import chendong_s5_via_interface as VI
from _paths import CHD_ROOT

LEARN_CFG = CHD_ROOT / "config/chendong-learn-config.json"
IFACE_CFG = CHD_ROOT / "config/chendong-s5-interface.json"

# 接口契约 forbidden 里的 4 条红线（底线）
REQUIRED_FORBIDDEN = {
    "train_on_4090_then_freeze_for_chendong_readonly",
    "use_mnist_266_lif_as_chendong_net",
    "claim_27B_learned_from_this_instance",
    "flip_hasNeuralSubstrate_true_on_small_smoke",
}


def _learn_cfg() -> dict:
    return json.loads(LEARN_CFG.read_text(encoding="utf-8"))


def _iface_cfg() -> dict:
    return json.loads(IFACE_CFG.read_text(encoding="utf-8"))


def test_exam_facts_path_single_sourced() -> None:
    cfg = _learn_cfg()
    declared = (CHD_ROOT / cfg["pipeline"]["examFacts"]).resolve()
    assert declared == EF.FACTS.resolve(), (
        f"config pipeline.examFacts={declared} 与 chendong_exam_facts.FACTS={EF.FACTS} 漂移"
    )


def test_s5_interface_path_single_sourced() -> None:
    cfg = _learn_cfg()
    declared = (CHD_ROOT / cfg["subjectScale"]["interface"]).resolve()
    assert declared == IFACE_CFG.resolve()
    assert VI.IFACE.resolve() == declared, "via_interface.IFACE 与 config subjectScale.interface 漂移"
    assert SR.IFACE.resolve() == declared, "small_readout.IFACE 与 config subjectScale.interface 漂移"


def test_interface_ckpt_matches_code_default() -> None:
    iface = _iface_cfg()
    declared = (CHD_ROOT / iface["persist"]["ckpt"]).resolve()
    assert declared == VI.DEFAULT_CKPT.resolve(), (
        f"接口 persist.ckpt={declared} 与 via_interface.DEFAULT_CKPT={VI.DEFAULT_CKPT} 漂移"
    )


def test_interface_forbidden_contains_redlines() -> None:
    iface = _iface_cfg()
    have = set(iface.get("forbidden") or [])
    assert REQUIRED_FORBIDDEN <= have, f"接口契约缺底线条款：{REQUIRED_FORBIDDEN - have}"


def test_interface_schema_matches_emitter(monkeypatch, tmp_path: Path) -> None:
    # 安全：--random --no-load --no-save --no-update，只读接口、不碰真实 ckpt/证据
    monkeypatch.setattr(VI, "OUT", tmp_path / "s5-via-interface.json")
    monkeypatch.setattr(
        sys, "argv", ["x", "--random", "--no-load", "--no-save", "--no-update"]
    )
    assert VI.main() == 0
    payload = json.loads(VI.OUT.read_text(encoding="utf-8"))
    assert payload["interface"] == _iface_cfg()["schema"]
    # 底线字段必须在（不翻基底 / 非 27B / 非 MNIST-266）
    assert payload["has_neural_substrate"] is False
    assert payload["not_27b"] is True
    assert payload["not_mnist_266"] is True
    assert payload["teacher_is_not_emit"] is True
    assert payload["wrote_episode"] is False
