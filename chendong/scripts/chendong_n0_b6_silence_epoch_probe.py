#!/usr/bin/env python3
"""B6 沉默真因·第二刀：逐 epoch 追踪 `wf_in`，定位何时开始变负（只读，推进面）。

上一刀（`chendong_n0_b6_silence_probe.py`）已锁定：训练后 `wf_in` 系统性为负、
从不超阈值 → B6 不发放。本探针**不改任何机制**，只把训练按 epoch 拆开，在每
个 epoch 末量一次答题时的 `wf_in` 均值/负占比/够阈拍数，看 `wf_in` 从**哪一
epoch** 起翻负、B6 从何时起停发——为将来「改哪一步」的裁示提供依据。

判读：
- 若 `wf_in` 在第 1 个 epoch 内就翻负 → 是「**局部规则一开训就推负**」。
- 若 `wf_in` 前几 epoch 仍正、后段才翻负 → 是「**累积漂移**」。
只写 `n0-b6-silence-epoch-probe.json`，不覆盖官方证据、不写检查点。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_ind_probe import _build, split_stages, compare_vocab
from chendong_n0_b6_silence_probe import _wf_in_stats
from s5_arch_blackboard import Blackboard
from s5_arch_outer_loop import run_outer_loop
from s5_arch_consolidate import consolidate_sentence
from s5_b4_latency import make_b5_lif

EPOCHS = int(os.environ.get("N0_B6_EPOCHS", "8"))
K_LOOP = 6
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0").split(","))


def _teach_one_epoch(stage1, b6, b10, b14, b15, opt, device, rows, ind_head, ind_opt, ind_input) -> None:
    """复制 `chendong_n0_ind_probe._teach` 的内层单遍历（仅训练，不评估），便于逐 epoch 采样。"""
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["teach"], device)
        write_log: list[dict] = []
        run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=int(rec["label"]), teach=True, k_loop=K_LOOP,
            train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
            write_log=write_log, wh_cap_supervise=True, ewc=None,
            ind_head=ind_head, ind_opt=ind_opt, ind_input=ind_input,
        )
        consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab) -> dict:
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, False)
    traj = [{"epoch": 0, **_wf_in_stats(stage1, b6, b10, device, first)}]
    for ep in range(1, EPOCHS + 1):
        _teach_one_epoch(stage1, b6, b10, b14, b15, opt, device, first, ind_head, ind_opt, None)
        traj.append({"epoch": ep, **_wf_in_stats(stage1, b6, b10, device, first)})
    return {"seed": seed, "trajectory": traj}


def main() -> int:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    results = [_one(seed, first, second, vocab) for seed in SEEDS]
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kind": "probe",
        "note": "B6 沉默真因·第二刀：逐 epoch 追踪 wf_in（不改机制）",
        "threshold": 1.0,
        "epochs": EPOCHS,
        "seeds": results,
    }
    out = OUTBOX / "n0-b6-silence-epoch-probe.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
