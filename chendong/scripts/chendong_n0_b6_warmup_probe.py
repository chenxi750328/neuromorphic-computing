#!/usr/bin/env python3
"""B6 待裁旁证：只在每个阶段的第 1 个 epoch 把第三因子按 0。

诊断说沉默发生在首 epoch 的负向更新。本臂只跳过这一下（epoch_index==0 时 m 按 0），
第 2 个 epoch 起恢复有符号 m。主路径默认不改。从初值各起，不写检查点。

若训完 B6 仍不发放，说明「只暖第 1 个 epoch」盖不住后面的负推。
只写 `n0-b6-warmup-probe.json`。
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
from chendong_n0_b6_alive_arm_probe import EPOCHS, K_LOOP, _one as _alive_one
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from chendong_n0_ind_probe import _build, _fisher, _hits, compare_vocab, split_stages
from chendong_n0_o2_trigger_probe import _wf_stats
from chendong_n0_task_metric_caveat_probe import _activity_stats
from s5_arch_blackboard import B6FastLayer

EPOCHS_NOTE = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))


def m_warmup(m: float, epoch_index: int) -> float:
    """只在第 1 个 epoch（下标 0）把 m 按 0。之后原样。"""
    return 0.0 if int(epoch_index) == 0 else float(m)


def bind_epoch0_zero(b6: B6FastLayer) -> None:
    orig = b6.local_update
    b6.warmup_epoch = -1

    def gated(s1, mem_f, e, m_t, _orig=orig):
        return _orig(s1, mem_f, e, m_warmup(m_t, b6.warmup_epoch))

    b6.local_update = gated


def _teach_warmup(stage1, b6, b10, b14, b15, opt, device, rows, ewc, ind_head, ind_opt) -> None:
    """与主路径教学同序。每个阶段的 epoch 0 把 m 按 0，其后恢复有符号 m。"""
    from s5_arch_blackboard import Blackboard
    from s5_arch_consolidate import consolidate_sentence
    from s5_arch_outer_loop import run_outer_loop
    from s5_b4_latency import make_b5_lif

    for epoch in range(EPOCHS):
        b6.warmup_epoch = epoch
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            write_log: list[dict] = []
            run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=K_LOOP,
                train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
                write_log=write_log, wh_cap_supervise=True, ewc=ewc,
                ind_head=ind_head, ind_opt=ind_opt, ind_input=None,
                o2_stdp=None,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed: int, first, second, vocab, arm: str) -> dict:
    if arm == "baseline":
        return _alive_one(seed, first, second, vocab, "baseline")
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, False)
    bind_epoch0_zero(b6)
    _teach_warmup(stage1, b6, b10, b14, b15, opt, device, first, None, ind_head, ind_opt)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, False, None)
    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)
    _teach_warmup(stage1, b6, b10, b14, b15, opt, device, second, ewc, ind_head, ind_opt)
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
    for arm in ("baseline", "warmup_epoch0"):
        seeds = [_one(seed, first, second, vocab, arm) for seed in SEEDS]
        arms.append({"arm": arm, "seeds": seeds})
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kind": "probe",
        "note": "B6 暖启动：每阶段第 1 个 epoch 的 m 按 0。不改主路径默认，不写检查点。",
        "epochs": EPOCHS_NOTE,
        "arms": arms,
    }
    out = OUTBOX / "n0-b6-warmup-probe.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
