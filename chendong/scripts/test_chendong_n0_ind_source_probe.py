#!/usr/bin/env python3
"""独立读出「来源拆分」探针的单测（只守护读出正确性，不跑网络重放）。

守护：同一次前向里 `_hits_both` 分别按 final_logits / ind_logits 的 argmax 计数，
两个头互不串味——避免把「答案取哪个头」这个变量写反。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_n0_ind_source_probe as P


class _FakeStage1:
    def _b1a_b2a_b3(self, text, device):
        return torch.zeros(1, 64)


def _fake_run_outer_loop(v, b6, b10, b14, b15, make_b5, bb, **kwargs):
    # final_logits：正确类是 0；ind_logits：正确类是 1。用于区分两个头。
    final_logits = torch.tensor([[5.0, 0.0, 0.0]])
    ind_logits = torch.tensor([[0.0, 5.0, 0.0]])
    return {"final_logits": final_logits, "ind_logits": ind_logits}


def test_hits_both_reads_the_right_head(monkeypatch) -> None:
    monkeypatch.setattr(P, "run_outer_loop", _fake_run_outer_loop)
    monkeypatch.setattr(P, "make_b5_lif", lambda **k: None)
    monkeypatch.setattr(P, "Blackboard", lambda: None)

    # label=0 → B10 对、ind 错；label=1 → B10 错、ind 对。
    rows = [{"exam": "a", "label": 0}, {"exam": "b", "label": 1}]
    b10_hits, ind_hits = P._hits_both(
        _FakeStage1(), None, None, None, None, torch.device("cpu"), rows, None
    )
    assert b10_hits == 1
    assert ind_hits == 1


def test_probe_targets_ind_arm_training() -> None:
    # 训练配置须与 ind 臂一致：独立头接前端电流。
    assert P.IND_INPUT == "front"


if __name__ == "__main__":
    import types

    class _MP:
        def setattr(self, obj, name, val):
            setattr(obj, name, val)

    test_hits_both_reads_the_right_head(_MP())
    test_probe_targets_ind_arm_training()
    print("ok")
