#!/usr/bin/env python3
"""O2 双模态触发条件定位（诊断探针，推进面）。

背景：O2 臂（Wf 两因子 STDP）5 种子呈双模态——seed1/2/3 余弦 ~0.9（高）、
seed0/4 ~0.2（塌）。设计稿第 8 条写明「何时冲高、何时塌到 0.2 尚未定位」。

本探针**不改 O2 规则**，只把 O2 那条路径跑一遍并加**只读观测量**，逐种子记：
Wf 初值/终值统计（Fro/饱和比例）、表征的「表面敏感度」（同事实两种问法是否分开）
与「内容敏感度」（不同事实之间表征是否分开）。

假设：高模态=表征塌成常量（不同事实也像）；塌模态=表征忠于表面形式（不同问法也分开）。

只写 `n0-o2-trigger-probe.json`，不覆盖官方 O2 证据、不写检查点、不翻基底。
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
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif
from s5_o2_stdp import O2Stdp
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2,3,4").split(","))


def _repr(stage1, b6, b10, device, text) -> torch.Tensor:
    bb = Blackboard()
    v = stage1._b1a_b2a_b3(text, device)
    with torch.no_grad():
        st = run_one_sample_tick_loop(
            v, b6, b10, bb, make_b5_lif(beta=0.9), y=None, t_steps=8, teach=False
        )
    return st["acc_f_spikes"].squeeze(0)


def _wf_stats(w: torch.Tensor) -> dict:
    a = w.detach().abs()
    return {
        "fro": round(float(w.norm()), 6),
        "mean_abs": round(float(a.mean()), 6),
        "frac_gt_0.9": round(float((a > 0.9).float().mean()), 6),
        "frac_gt_0.5": round(float((a > 0.5).float().mean()), 6),
        "n_nonzero": int((a > 1e-6).sum()),
    }


def _teach_o2(stage1, b6, b10, b14, b15, device, rows, epoch_log=None) -> None:
    o2 = O2Stdp(b6)
    for epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            with torch.no_grad():
                run_outer_loop(
                    v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                    y=None, teach=True, k_loop=6,
                    train_wp_opt=None, train_wh_opt=None, update_wg=False,
                    wh_cap_supervise=False, o2_stdp=o2,
                )
        if epoch_log is not None:
            t = torch.stack([_repr(stage1, b6, b10, device, r["teach"]) for r in rows])
            epoch_log.append({
                "epoch": epoch + 1,
                "repr_norm_mean": round(float(t.norm(dim=1).mean()), 6),
                "cross_fact_cos": round(float(F.cosine_similarity(t.unsqueeze(0), t.unsqueeze(1), dim=2).mean()), 6),
            })


def _one(seed, rows, vocab) -> dict:
    stage1, b6, b10, b14, b15, _o, _ow, device = _fresh_same_arch(seed, vocab, "char")
    wf0 = _wf_stats(b6.Wf)

    teach0 = torch.stack([_repr(stage1, b6, b10, device, r["teach"]) for r in rows])
    exam0 = torch.stack([_repr(stage1, b6, b10, device, r["exam"]) for r in rows])

    epoch_log: list[dict] = []
    _teach_o2(stage1, b6, b10, b14, b15, device, rows, epoch_log=epoch_log)

    wf1 = _wf_stats(b6.Wf)
    teach1 = torch.stack([_repr(stage1, b6, b10, device, r["teach"]) for r in rows])
    exam1 = torch.stack([_repr(stage1, b6, b10, device, r["exam"]) for r in rows])

    para = float(F.cosine_similarity(teach1, exam1, dim=1).mean())
    cross = float(F.cosine_similarity(teach1.unsqueeze(0), teach1.unsqueeze(1), dim=2).mean())
    cross_exam = float(F.cosine_similarity(exam1.unsqueeze(0), exam1.unsqueeze(1), dim=2).mean())

    return {
        "seed": seed,
        "para_cos": round(para, 6),
        "cross_fact_cos": round(cross, 6),
        "cross_fact_cos_exam": round(cross_exam, 6),
        "para_cos_before": round(float(F.cosine_similarity(teach0, exam0, dim=1).mean()), 6),
        "cross_fact_cos_before": round(float(F.cosine_similarity(teach0.unsqueeze(0), teach0.unsqueeze(1), dim=2).mean()), 6),
        "repr_norm_mean": round(float(teach1.norm(dim=1).mean()), 6),
        "repr_norm_mean_before": round(float(teach0.norm(dim=1).mean()), 6),
        "wf0": wf0,
        "wf1": wf1,
        "wf_norm_growth": round(wf1["fro"] - wf0["fro"], 6),
        "epoch_trajectory": epoch_log,
    }


def main() -> None:
    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    out = []
    for seed in SEEDS:
        rec = _one(seed, rows, vocab)
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    path = OUTBOX / "n0-o2-trigger-probe.json"
    path.write_text(json.dumps({
        "schema": "n0-o2-trigger-probe-v0",
        "note": "O2 双模态触发条件定位（诊断）：同一条 O2 路径加只读观测量，逐种子记 Wf 统计/表征内容敏感度与表面敏感度。不改 O2 规则、不写检查点。",
        "epochs": EPOCHS,
        "seeds": [int(s) for s in SEEDS],
        "written_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "rows": out,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
