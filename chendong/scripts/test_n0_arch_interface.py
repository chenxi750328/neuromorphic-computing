"""n0-arch-interface.json 一致性测试：只核常数内部算得对，不建网、不训练。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §九第1步、§7.2、§7.6、§6.6.3。
"""
from __future__ import annotations

import json
import sys

from _paths import CHD_ROOT

PATH = CHD_ROOT / "config/n0-arch-interface.json"


def _load() -> dict:
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_file_is_valid_json_and_not_a_claim_of_substrate() -> None:
    d = _load()
    assert d["schema"] == "n0-full-arch-interface-v0"
    assert "substrate" not in d.get("note", "").lower() or "false" in d["note"]


def test_k_active_within_blackboard_size() -> None:
    d = _load()
    bb = d["blackboard"]
    assert bb["k_active"] <= bb["K"]
    assert bb["K"] == 32
    assert bb["D"] == 256
    assert bb["k_active"] == 8


def test_b14_wp_param_count() -> None:
    d = _load()
    wp = d["B14_proposition"]
    h, w = wp["Wp_shape"]
    assert h * w == wp["Wp_params"] == 4096


def test_b15_wg_wh_param_counts() -> None:
    d = _load()
    b15 = d["B15_outer_loop"]
    hg, wg = b15["Wg_shape"]
    assert hg * wg == b15["Wg_params"] == 8192
    hh, wh = b15["Wh_shape"]
    assert hh * wh + b15["Wh_bias"] == b15["Wh_params"] == 9


def test_halt_and_loop_cap() -> None:
    d = _load()
    b15 = d["B15_outer_loop"]
    assert b15["K_loop"] == 6
    assert b15["halt_threshold"] == 0.5
    # 初始 halt_k 必须 < 0.5，即"初始倾向继续想"（设计稿 §6.6.3 表）
    assert b15["lif_h_spike_rate_calibration"]["initial_halt_k"] < b15["halt_threshold"]


def test_spike_rate_calibration_matches_target() -> None:
    d = _load()
    b15 = d["B15_outer_loop"]
    g = b15["lif_g_spike_rate_calibration"]
    assert g["target_spikes"] / g["steps"] == g["target_rate"] == 0.5
    h = b15["lif_h_spike_rate_calibration"]
    assert h["target_spikes"] / h["steps"] == h["target_rate"] == 0.25


def test_h_k_has_eight_dims() -> None:
    d = _load()
    assert len(d["B15_outer_loop"]["h_k_dims"]) == 8


def test_param_summary_sums_to_grand_total() -> None:
    d = _load()
    ps = d["params_summary"]
    slow = ps["slow_backprop_path"]
    assert slow["B2a"] + slow["B10"] + slow["Wp"] == slow["total"] == 38164
    total = (
        slow["total"]
        + ps["self_supervised_backprop_path"]["Wh_plus_bias"]
        + ps["local_rule_path"]["total"]
    )
    assert total == ps["grand_total"] == 50461


def test_local_rule_path_sums() -> None:
    d = _load()
    lr = d["params_summary"]["local_rule_path"]
    assert lr["Wf"] + lr["Wg"] == lr["total"] == 12288


def test_six_arch_live_checks_named() -> None:
    d = _load()
    expected = {"T-INFO", "FAST-LIVE", "NG-LIVE", "WS-LIVE", "CONSOL-LIVE", "LOOP-LIVE"}
    assert set(d["arch_live_checks"]) == expected
    assert len(d["arch_live_checks"]) == 6


def test_learning_lambda_and_lr_frozen() -> None:
    d = _load()
    learn = d["learning"]
    assert learn["ewc_lambda"] == 100.0
    assert learn["adam_lr"] == 0.003
    assert learn["weight_decay"] == 0.0


def test_not_yet_built_list_nonempty() -> None:
    """本文件只冻常数；显式列出待建清单，防止有人把冻常数误读成已实现。"""
    d = _load()
    assert len(d["not_yet_built"]) >= 5


def main() -> int:
    test_file_is_valid_json_and_not_a_claim_of_substrate()
    test_k_active_within_blackboard_size()
    test_b14_wp_param_count()
    test_b15_wg_wh_param_counts()
    test_halt_and_loop_cap()
    test_spike_rate_calibration_matches_target()
    test_h_k_has_eight_dims()
    test_param_summary_sums_to_grand_total()
    test_local_rule_path_sums()
    test_six_arch_live_checks_named()
    test_learning_lambda_and_lr_frozen()
    test_not_yet_built_list_nonempty()
    print("PASS test_n0_arch_interface")
    return 0


if __name__ == "__main__":
    sys.exit(main())
