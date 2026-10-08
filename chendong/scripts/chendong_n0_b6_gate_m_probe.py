#!/usr/bin/env python3
"""B6 待裁旁证：只丢掉第三因子的负半，任务数和发放会不会一起变。

主路径默认仍是有符号 `m=2·softmax[y]−1`。本探针**不改那条默认**，只在本进程里
包住这一支网的 `local_update`：`m` 为负时按 0 改 `Wf`（正的一半照旧）。
两臂从初值各起，不写检查点。

判读留给评审：这是「门控」选项的并排数字，不是已经改规则。
只写 `n0-b6-gate-m-probe.json`。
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
from chendong_n0_ind_probe import _build, _fisher, _hits, split_stages, compare_vocab
from chendong_n0_o2_trigger_probe import _wf_stats
from chendong_n0_task_metric_caveat_probe import _activity_stats
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from chendong_n0_b6_alive_arm_probe import _teach
from s5_arch_blackboard import B6FastLayer

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))


def m_nonneg(m: float) -> float:
    """门控：负的第三因子不推 Wf。正的一半原样留下。"""
    return float(m) if float(m) > 0.0 else 0.0


def bind_nonneg_gate(b6: B6FastLayer) -> None:
    orig = b6.local_update

    def gated(s1, mem_f, e, m_t, _orig=orig):
        return _orig(s1, mem_f, e, m_nonneg(m_t))

    b6.local_update = gated


def _one(seed: int, first, second, vocab, arm: str) -> dict:
    if arm == "baseline":
        return _alive_one(seed, first, second, vocab, "baseline")
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, False)
    bind_nonneg_gate(b6)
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
        "wf_final": _wf_stats(b6.Wf),
    }


def main() -> int:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for arm in ("baseline", "gate_nonneg"):
        seeds = [_one(seed, first, second, vocab, arm) for seed in SEEDS]
        arms.append({"arm": arm, "seeds": seeds})
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kind": "probe",
        "note": "B6 门控臂：m<0 时不推 Wf。不改主路径默认，不写检查点。",
        "epochs": EPOCHS,
        "arms": arms,
    }
    out = OUTBOX / "n0-b6-gate-m-probe.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
