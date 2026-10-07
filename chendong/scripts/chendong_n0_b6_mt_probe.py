#!/usr/bin/env python3
"""B6 沉默真因·第三刀：量第三因子 `m_t` 的符号分布（只读，推进面）。

前两刀已证：训练后 `wf_in` 净负（B6 沉默），且突变在**首 epoch 内**。`Wf` 的
更新是 `Wf += ETA_FAST · m_t · e`，其中 `e` 全非负；故若 `m_t` 在首 epoch 多为
负，`Wf` 必被**负向**推。本探针**不改机制**，hook `b6.local_update` 记每次调用
的 `m_t`，逐 epoch 报「负占比 / 均值」，看首 epoch 是否 m_t 强负。

判读：
- 若首 epoch `m_t` 绝大多数为负（均值 ≈ −0.9 = 20 类随机时的 `2·0.05−1`）→
  `Wf` 从一开训就被**负向推**，与 `wf_in` 首 epoch 翻负**因果一致**。
只写 `n0-b6-mt-probe.json`，不覆盖官方证据、不写检查点。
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
from s5_arch_blackboard import Blackboard
from s5_arch_outer_loop import run_outer_loop
from s5_arch_consolidate import consolidate_sentence
from s5_b4_latency import make_b5_lif

EPOCHS = int(os.environ.get("N0_B6_EPOCHS", "8"))
K_LOOP = 6
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0").split(","))


def _summarize(ms: list[float]) -> dict:
    if not ms:
        return {"n": 0, "neg_frac": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": len(ms),
        "neg_frac": round(sum(1 for m in ms if m < 0) / len(ms), 6),
        "mean": round(sum(ms) / len(ms), 6),
        "min": round(min(ms), 6),
        "max": round(max(ms), 6),
    }


def _one(seed, vocab, first, second) -> dict:
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, False)
    per_epoch: list[list[float]] = []

    orig_update = b6.local_update
    cur: list[float] = []

    def wrapped(s1, mem_f, e, m_t):
        cur.append(float(m_t))
        return orig_update(s1, mem_f, e, m_t)

    b6.local_update = wrapped
    try:
        for ep in range(EPOCHS):
            cur = []
            for rec in first:
                bb = Blackboard()
                v = stage1._b1a_b2a_b3(rec["teach"], device)
                write_log: list[dict] = []
                run_outer_loop(
                    v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                    y=int(rec["label"]), teach=True, k_loop=K_LOOP,
                    train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
                    write_log=write_log, wh_cap_supervise=True, ewc=None,
                    ind_head=ind_head, ind_opt=ind_opt, ind_input=None,
                )
                consolidate_sentence(b6, b10, bb, write_log)
            per_epoch.append(list(cur))
    finally:
        b6.local_update = orig_update

    return {
        "seed": seed,
        "per_epoch": [_summarize(ms) for ms in per_epoch],
        "first_epoch": _summarize(per_epoch[0] if per_epoch else []),
        "all": _summarize([m for ms in per_epoch for m in ms]),
    }


def main() -> int:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    results = [_one(seed, vocab, first, second) for seed in SEEDS]
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kind": "probe",
        "note": "B6 沉默真因·第三刀：m_t 符号分布（不改机制）",
        "epochs": EPOCHS,
        "seeds": results,
    }
    out = OUTBOX / "n0-b6-mt-probe.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
