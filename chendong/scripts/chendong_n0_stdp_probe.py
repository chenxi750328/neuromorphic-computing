#!/usr/bin/env python3
"""STDP（第 14 条）探针：显式有限时间窗的脉冲配对 STDP，与 O2 的迹 STDP 并排。

指标同 O2：20 条教句/考句在 B6 快层 8 拍累计脉冲上的余弦均值（「两种问法是否靠近」）。
五组：不改权 / 三因子(tf) / 三因子+读出Adam(tf_full) / O2 迹 STDP / 第14条 窗 STDP（W=1,2,3）。
只在 Wf 上走各自局部规则。不写检查点。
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
from s5_stdp_window import StdpWindow
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))
WINDOWS = (1, 2, 3)


def compare_vocab(rows):
    return build_vocab([r["teach"] for r in rows])


def _repr(stage1, b6, b10, device, text) -> torch.Tensor:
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


def _teach(stage1, b6, b10, b14, b15, device, rows, mode, opt=None, window=2) -> None:
    o2 = O2Stdp(b6) if mode == "o2" else None
    win = StdpWindow(b6, window=window) if mode == "stdp" else None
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
                        y=(None if mode in ("o2", "stdp") else int(rec["label"])),
                        teach=True, k_loop=6,
                        train_wp_opt=None, train_wh_opt=None, update_wg=False,
                        wh_cap_supervise=False, o2_stdp=o2, stdp_win=win,
                    )


def _one(seed, rows, vocab) -> dict:
    s1, b6, b10, b14, b15, _o, _w, dev = _fresh_same_arch(seed, vocab, "char")
    before = _mean_paraphrase_cos(s1, b6, b10, dev, rows)

    s1t, b6t, b10t, b14t, b15t, _o2, _w2, devt = _fresh_same_arch(seed, vocab, "char")
    _teach(s1t, b6t, b10t, b14t, b15t, devt, rows, "tf")
    tf = _mean_paraphrase_cos(s1t, b6t, b10t, devt, rows)

    s1f, b6f, b10f, b14f, b15f, optf, _wf, devf = _fresh_same_arch(seed, vocab, "char")
    _teach(s1f, b6f, b10f, b14f, b15f, devf, rows, "tf_full", optf)
    tf_full = _mean_paraphrase_cos(s1f, b6f, b10f, devf, rows)

    s1o, b6o, b10o, b14o, b15o, _o3, _w3, devo = _fresh_same_arch(seed, vocab, "char")
    _teach(s1o, b6o, b10o, b14o, b15o, devo, rows, "o2")
    o2 = _mean_paraphrase_cos(s1o, b6o, b10o, devo, rows)

    windows = {}
    for W in WINDOWS:
        s1w, b6w, b10w, b14w, b15w, _o4, _w4, devw = _fresh_same_arch(seed, vocab, "char")
        _teach(s1w, b6w, b10w, b14w, b15w, devw, rows, "stdp", window=W)
        windows[f"W{W}"] = _mean_paraphrase_cos(s1w, b6w, b10w, devw, rows)

    return {
        "seed": seed,
        "para_cos_none": before,
        "para_cos_tf": tf,
        "para_cos_tf_full": tf_full,
        "para_cos_o2": o2,
        "para_cos_stdp": windows,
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
    fname = "n0-stdp-compare-latest.json" if len(SEEDS) == 3 else "n0-stdp-compare-5seed.json"
    path = OUTBOX / fname
    path.write_text(json.dumps({
        "schema": "n0-stdp-compare-v0",
        "note": f"第14条 STDP：显式有限时间窗 W 的脉冲配对 STDP，作用在 Wf（pre=慢核 s1, post=快层 sf），A±=0.02、裁±1、无标签无m无反向；样本跑完结算一次。对照 O2 迹 STDP、三因子、不改权。指标=20 条教句/考句 B6 表征余弦均值。8 epoch，{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}），W=1/2/3。不写检查点。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "windows": list(WINDOWS),
        "written_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "seeds": out,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
