"""睡眠回灌测试：只改B10、双轨记账、CONSOL-LIVE。"""
from __future__ import annotations

import sys

import torch

from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard, run_one_sample_tick_loop
from s5_arch_consolidate import consolidate_step, run_dual_track_consolidation
from s5_b4_latency import make_b5_lif


def _build_write_log(seed: int, n_sentences: int = 5) -> list[dict]:
    torch.manual_seed(seed)
    b6 = B6FastLayer()
    b10 = B10Readout()
    write_log: list[dict] = []
    for i in range(n_sentences):
        bb = Blackboard()
        lif5 = make_b5_lif(beta=0.9)
        v = torch.randn(1, 64)
        v = v / v.norm()
        run_one_sample_tick_loop(
            v, b6, b10, bb, lif5, y=i % 20, t_steps=8, teach=True, write_log=write_log
        )
    return write_log, b10


def test_empty_write_log_is_skipped() -> None:
    b10 = B10Readout()
    result = consolidate_step(b10, [])
    assert result["skipped"] is True


def test_consolidate_changes_b10_weights() -> None:
    write_log, b10 = _build_write_log(seed=0)
    assert len(write_log) > 0, "本轮没写过黑板，无法测巩固——上游逻辑有问题"
    before = b10.fc.weight.clone()
    result = consolidate_step(b10, write_log)
    assert result["skipped"] is False
    assert result["n_entries"] <= 8
    assert not torch.allclose(b10.fc.weight, before), "巩固应该真改了 B10 读出突触"


def test_dual_track_gate_and_diag_differ() -> None:
    write_log, b10 = _build_write_log(seed=1)
    out = run_dual_track_consolidation(b10, write_log)
    assert out["consol_live_pass"] is True, "CONSOL-LIVE 未过：gate 轨与 diag 轨 B10 权重相同"


def test_gate_track_matches_pre_consolidation() -> None:
    """gate 轨必须等于「巩固前」的权重，验收三数不能含回灌增益。"""
    write_log, b10 = _build_write_log(seed=2)
    before_state = {k: v.clone() for k, v in b10.state_dict().items()}
    out = run_dual_track_consolidation(b10, write_log)
    for k in before_state:
        assert torch.allclose(out["gate_state"][k], before_state[k]), f"gate 轨 {k} 不等于巩固前"


def test_top_k_capped_at_eight() -> None:
    write_log, b10 = _build_write_log(seed=3, n_sentences=8)  # 多句子，写日志会超过8条
    result = consolidate_step(b10, write_log)
    assert result["n_entries"] <= 8


def main() -> int:
    test_empty_write_log_is_skipped()
    test_consolidate_changes_b10_weights()
    test_dual_track_gate_and_diag_differ()
    test_gate_track_matches_pre_consolidation()
    test_top_k_capped_at_eight()
    print("PASS test_s5_arch_consolidate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
