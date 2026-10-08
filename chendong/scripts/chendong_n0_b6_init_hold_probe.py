#!/usr/bin/env python3
"""B6 待裁旁证：Wf 停在设计初值 N(0, 0.05)，第三因子不推它。

门控和「只暖第 1 个 epoch」已经测过。这一臂是「初值」：整个训练 m 按 0，
Wf 保持构造时的采样。主路径默认不改。从初值各起，不写检查点。
默认写 `n0-b6-init-hold-probe.json`；`N0_OUT` 可改文件名，避免盖掉已有种子。
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_b6_alive_arm_probe import _one as _alive_one
from chendong_n0_b6_alive_arm_probe import _teach
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from chendong_n0_ind_probe import _build, _fisher, _hits, compare_vocab, split_stages
from chendong_n0_o2_trigger_probe import _wf_stats
from chendong_n0_task_metric_caveat_probe import _activity_stats
from s5_arch_blackboard import B6FastLayer

SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))


def m_hold(_m: float) -> float:
    """初值保持：任何第三因子都不推 Wf。"""
    return 0.0


def bind_hold(b6: B6FastLayer) -> None:
    orig = b6.local_update

    def held(s1, mem_f, e, m_t, _orig=orig):
        return _orig(s1, mem_f, e, m_hold(m_t))

    b6.local_update = held


def _one(seed: int, first, second, vocab, arm: str) -> dict:
    if arm == "baseline":
        return _alive_one(seed, first, second, vocab, "baseline")
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, False)
    wf0 = b6.Wf.detach().clone()
    bind_hold(b6)
    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, ind_head, ind_opt, None)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, False, None)
    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)
    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, ind_head, ind_opt, None)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second, ind_head, False, None)
    retest = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, False, None)
    activity = _activity_stats(stage1, b6, b10, device, first)
    return {
        "seed": seed,
        "exam_first": exam1,
        "exam_second": exam2,
        "retest_first": retest,
        "b6_sf_spikes": activity["sf_spikes_total"],
        "b6_s1_spikes": activity["s1_spikes_total"],
        "wf_unchanged": bool(torch_equal(b6.Wf, wf0)),
        "wf_final": _wf_stats(b6.Wf),
    }


def torch_equal(a, b) -> bool:
    import torch
    return bool(torch.equal(a, b))


def main() -> int:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for arm in ("baseline", "init_hold"):
        seeds = [_one(seed, first, second, vocab, arm) for seed in SEEDS]
        arms.append({"arm": arm, "seeds": seeds})
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kind": "probe",
        "note": "B6 初值保持：m 恒按 0，Wf 停在 N(0,0.05)。不改主路径默认，不写检查点。",
        "epochs": 8,
        "arms": arms,
    }
    out_name = os.environ.get("N0_OUT", "n0-b6-init-hold-probe.json")
    out = OUTBOX / out_name
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
