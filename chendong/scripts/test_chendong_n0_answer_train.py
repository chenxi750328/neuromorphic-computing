"""写字训练入口的旋钮后缀。不跑训练。"""
from __future__ import annotations

from chendong_n0_answer_train import parse_spell_suffix


def test_approved_spell_suffix_is_the_80_epoch_knob_set() -> None:
    """已批字符串：字频权重、对比 0.5、脉冲层、阶段二也加对比。不加额外读出。"""
    knobs = parse_spell_suffix("-w-ctr0.5-ctrspk-ctr2")
    assert knobs["class_weighted"] is True
    assert knobs["contrast_w"] == 0.5
    assert knobs["contrast_level"] == "spike"
    assert knobs["contrast_stage2"] is True
    assert knobs["extra_dim"] == 0
    assert knobs["aux_detach"] is False
    assert knobs["front"] == "char"
    assert knobs["contrast_margin"] == 0.0
    assert knobs["contrast_tau"] == 0.07


def test_empty_suffix_does_not_turn_contrast_on() -> None:
    knobs = parse_spell_suffix("")
    assert knobs["contrast_w"] == 0.0
    assert knobs["contrast_level"] == "current"
    assert knobs["contrast_stage2"] is False
    assert knobs["class_weighted"] is False
    assert knobs["front"] == "char"


def test_aux_and_hash_flags() -> None:
    aux = parse_spell_suffix("-aux")
    assert aux["extra_dim"] == 64
    assert aux["aux_detach"] is False
    detached = parse_spell_suffix("-auxd")
    assert detached["aux_detach"] is True
    assert detached["extra_dim"] == 64
    assert parse_spell_suffix("-hash")["front"] == "hash"
    assert parse_spell_suffix("-charmix")["front"] == "charmix"
