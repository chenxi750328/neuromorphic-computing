#!/usr/bin/env python3
"""第 14 条 STDP（显式有限时间窗 W）指标口径复盘（诊断探针，推进面）。

承 O2 双模态定位（`chendong_n0_o2_trigger_probe.py`）：`para_cos` 无法区分
「同一事实两种问法**相对**靠近」与「**全局**塌缩使任意两两都靠近」。本探针对
第 14 条 STDP（W=1/2/3）套**同一套判别量**（表征范数 / 跨事实余弦），回答：

  第 14 条 W=1 的 `para_cos=0.990`（专用指标上「最稳正结果」）是否也受塌缩驱动？

不改 STDP 规则，复用 O2 探针的 `_repr` / `_wf_stats`（同一口径）。
只写 `n0-stdp-trigger-probe.json`，不覆盖官方 STDP 证据、不写检查点。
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
from chendong_n0_o2_trigger_probe import _repr, _wf_stats
from s5_arch_blackboard import Blackboard
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif
from s5_stdp_window import StdpWindow
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2,3,4").split(","))
WINDOWS = (1, 2, 3)


def _teach_stdp(stage1, b6, b10, b14, b15, device, rows, window: int, epoch_log=None) -> None:
    win = StdpWindow(b6, window=window)
    for epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            with torch.no_grad():
                run_outer_loop(
                    v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                    y=None, teach=True, k_loop=6,
                    train_wp_opt=None, train_wh_opt=None, update_wg=False,
                    wh_cap_supervise=False, stdp_win=win,
                )
        if epoch_log is not None:
            t = torch.stack([_repr(stage1, b6, b10, device, r["teach"]) for r in rows])
            epoch_log.append({
                "epoch": epoch + 1,
                "repr_norm_mean": round(float(t.norm(dim=1).mean()), 6),
                "cross_fact_cos": round(float(F.cosine_similarity(t.unsqueeze(0), t.unsqueeze(1), dim=2).mean()), 6),
            })


def _one_window(seed, rows, vocab, W) -> dict:
    stage1, b6, b10, b14, b15, _o, _w, device = _fresh_same_arch(seed, vocab, "char")
    wf0 = _wf_stats(b6.Wf)
    teach0 = torch.stack([_repr(stage1, b6, b10, device, r["teach"]) for r in rows])
    exam0 = torch.stack([_repr(stage1, b6, b10, device, r["exam"]) for r in rows])

    epoch_log: list[dict] = []
    _teach_stdp(stage1, b6, b10, b14, b15, device, rows, W, epoch_log=epoch_log)

    wf1 = _wf_stats(b6.Wf)
    teach1 = torch.stack([_repr(stage1, b6, b10, device, r["teach"]) for r in rows])
    exam1 = torch.stack([_repr(stage1, b6, b10, device, r["exam"]) for r in rows])

    para = float(F.cosine_similarity(teach1, exam1, dim=1).mean())
    cross = float(F.cosine_similarity(teach1.unsqueeze(0), teach1.unsqueeze(1), dim=2).mean())

    return {
        "W": W,
        "para_cos": round(para, 6),
        "cross_fact_cos": round(cross, 6),
        "para_cos_before": round(float(F.cosine_similarity(teach0, exam0, dim=1).mean()), 6),
        "cross_fact_cos_before": round(float(F.cosine_similarity(teach0.unsqueeze(0), teach0.unsqueeze(1), dim=2).mean()), 6),
        "repr_norm_mean": round(float(teach1.norm(dim=1).mean()), 6),
        "repr_norm_mean_before": round(float(teach0.norm(dim=1).mean()), 6),
        "wf0": wf0,
        "wf1": wf1,
        "wf_norm_growth": round(wf1["fro"] - wf0["fro"], 6),
        "epoch_trajectory": epoch_log,
    }


def _one(seed, rows, vocab) -> dict:
    return {"seed": seed, "windows": {f"W{W}": _one_window(seed, rows, vocab, W) for W in WINDOWS}}


def main() -> None:
    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    out = []
    for seed in SEEDS:
        rec = _one(seed, rows, vocab)
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    path = OUTBOX / "n0-stdp-trigger-probe.json"
    path.write_text(json.dumps({
        "schema": "n0-stdp-trigger-probe-v0",
        "note": "第 14 条 STDP（显式窗 W=1/2/3）套 O2 同款判别量（表征范数/跨事实余弦）的诊断：验 W=1 的 para_cos≈0.99 是否也受塌缩驱动。不改规则、不写检查点。",
        "epochs": EPOCHS,
        "windows": list(WINDOWS),
        "seeds": [int(s) for s in SEEDS],
        "written_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "rows": out,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
