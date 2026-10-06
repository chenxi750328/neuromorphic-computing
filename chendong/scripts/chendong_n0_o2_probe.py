#!/usr/bin/env python3
"""O2 探针：只看脉冲先后、不看对错，Wf 改两因子 STDP。

指标（按设计稿第 8 条）：不单独考 20 条，只看同一事实的两种问法是否靠近。
用 B6 快层 8 拍累计脉冲 `acc_f_spikes`（64 维）当表征，算 20 条里每条
「教句表征」与「考卷问法表征」的余弦，取均值。三组：不改权 / 三因子 / O2。

O2 无标签（y=None）、无反向、无 m；三因子组用标签算 m，但同样只在 Wf 上走局部规则（无 Adam）。
不写检查点。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import _fresh_same_arch
from s5_arch_blackboard import Blackboard, run_one_sample_tick_loop
from s5_arch_consolidate import consolidate_sentence
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif
from s5_o2_stdp import O2Stdp
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))


def compare_vocab(rows):
    return build_vocab([r["teach"] for r in rows])


def _repr(stage1, b6, b10, device, text) -> torch.Tensor:
    """一条句子的 B6 快层 8 拍累计脉冲 [64]。不进外层、不改权。"""
    bb = Blackboard()
    v = stage1._b1a_b2a_b3(text, device)
    with torch.no_grad():
        st = run_one_sample_tick_loop(
            v, b6, b10, bb, make_b5_lif(beta=0.9), y=None, t_steps=8, teach=False
        )
    return st["acc_f_spikes"].squeeze(0)


def _mean_paraphrase_cos(stage1, b6, b10, device, rows) -> float:
    cs = []
    for rec in rows:
        a = _repr(stage1, b6, b10, device, rec["teach"])
        e = _repr(stage1, b6, b10, device, rec["exam"])
        cs.append(float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item()))
    return sum(cs) / len(cs)


def _teach(stage1, b6, b10, b14, b15, device, rows, mode: str, opt=None) -> None:
    """mode: 'tf' 三因子用标签、读出不训；'tf_full' 读出走 Adam（现在这条）；'o2' 两因子无标签。
    都只在 Wf 上走各自的局部规则。
    """
    o2 = O2Stdp(b6) if mode == "o2" else None
    full = mode == "tf_full"
    for _epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            write_log: list[dict] = []
            if full:
                run_outer_loop(
                    v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                    y=int(rec["label"]), teach=True, k_loop=6,
                    train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
                    write_log=write_log, wh_cap_supervise=True,
                )
                consolidate_sentence(b6, b10, bb, write_log)
            else:
                with torch.no_grad():
                    run_outer_loop(
                        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                        y=(None if mode == "o2" else int(rec["label"])),
                        teach=True, k_loop=6,
                        train_wp_opt=None, train_wh_opt=None, update_wg=False,
                        wh_cap_supervise=False, o2_stdp=o2,
                    )


def _one(seed, rows, vocab) -> dict:
    stage1, b6, b10, b14, b15, _opt, _owh, device = _fresh_same_arch(seed, vocab, "char")
    before = _mean_paraphrase_cos(stage1, b6, b10, device, rows)

    # 三因子组（Wf 三因子用标签，但读出不训 → m 无意义）。仅作对照。
    s1t, b6t, b10t, b14t, b15t, _o2, _ow2, devt = _fresh_same_arch(seed, vocab, "char")
    _teach(s1t, b6t, b10t, b14t, b15t, devt, rows, "tf")
    tf = _mean_paraphrase_cos(s1t, b6t, b10t, devt, rows)

    # 现在这条：读出走 Adam + Wf 三因子（m 有意义）。
    s1f, b6f, b10f, b14f, b15f, optf, _owf, devf = _fresh_same_arch(seed, vocab, "char")
    _teach(s1f, b6f, b10f, b14f, b15f, devf, rows, "tf_full", optf)
    tf_full = _mean_paraphrase_cos(s1f, b6f, b10f, devf, rows)

    # O2 组（无标签、两因子）。
    s1o, b6o, b10o, b14o, b15o, _o3, _ow3, devo = _fresh_same_arch(seed, vocab, "char")
    _teach(s1o, b6o, b10o, b14o, b15o, devo, rows, "o2")
    o2 = _mean_paraphrase_cos(s1o, b6o, b10o, devo, rows)

    return {
        "seed": seed,
        "para_cos_none": before,
        "para_cos_tf": tf,
        "para_cos_tf_full": tf_full,
        "para_cos_o2": o2,
    }


def main() -> None:
    rows = _facts()
    vocab = compare_vocab(rows)
    out = []
    for seed in SEEDS:
        rec = _one(seed, rows, vocab)
        out.append(rec)
        print(rec, flush=True)
    # 默认 3 种子写原证据路径；扩样本时另写 -5seed，不覆盖旧证据。
    fname = "n0-o2-compare-latest.json" if len(SEEDS) == 3 else "n0-o2-compare-5seed.json"
    path = OUTBOX / fname
    path.write_text(json.dumps({
        "schema": "n0-o2-compare-v0",
        "note": f"Wf 两因子 STDP（pre=慢核脉冲, post=快层脉冲, γ=0.8, A±=0.02, 裁±1）vs 三因子 vs 不改权。指标=20 条教句/考句 B6 表征余弦均值。8 epoch，{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}）。O2 无标签、无反向、无 m。不写检查点。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "written_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "seeds": out,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
