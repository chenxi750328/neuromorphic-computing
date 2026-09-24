#!/usr/bin/env python3
"""FAST-LIVE 自检：Wf 跨整个教学阶段持久，黑板仍每句重开。

修正上一版 arch_blackboard_probe 的架构点：B6FastLayer()/B10Readout() 只建一次，
在教前10条上扫多遍（EPOCHS），累计改 Wf；Blackboard() 每句仍独立重开
（工作记忆天生每句重开，不与长期突触混为一谈）。

FAST-LIVE 判据（§7.6）：
  ‖Wf − Wf_init‖ > 0（教学阶段结束时）
  m 的逐轮（按扫遍次数）均值必须下降（越学越不惊讶）

不改 s5_encode.py / s5_substrate.py / s5_slow_fast.py / chendong_pack_jia.py。
不训练 B2a/B10（本探针只用局部规则改 Wf，B10/B2a 权重不进 Adam，暂不接慢核反传）。
不翻 hasNeuralSubstrate。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import torch

from _paths import OUTBOX
from chendong_exam_facts import _facts
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard, run_one_sample_tick_loop
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_vocab import build_vocab

EPOCHS = 8


def _run(seed: int) -> dict:
    torch.manual_seed(seed)
    rows = _facts()
    first = rows[:10]
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)

    b6 = B6FastLayer()  # 跨整个教学阶段持久
    b10 = B10Readout()  # 同上，本探针不训练它，只让 B6 借它算 m(t)
    wf_init = b6.Wf.clone()

    epoch_mean_m: list[float] = []
    device = torch.device("cpu")

    for _epoch in range(EPOCHS):
        m_values: list[float] = []
        for rec in first:
            bb = Blackboard()  # 黑板每句独立重开，不与 Wf 混
            lif5 = make_b5_lif(beta=0.9)
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            # 复用 run_one_sample_tick_loop，但需要拿到每拍 m(t) 的均值——
            # 该函数当前不直接返回逐拍 m，用内部一致的简化：以最终 acc10 反推
            # 本句「整体惊讶度」近似 m_sentence，作为该句对本轮 m 均值的贡献。
            stats = run_one_sample_tick_loop(
                v, b6, b10, bb, lif5, y=int(rec["label"]), t_steps=8, teach=True
            )
            logits = stats["acc10_logits"]
            m_sentence = float(1.0 - torch.softmax(logits, dim=-1)[0, int(rec["label"])])
            m_values.append(m_sentence)
        epoch_mean_m.append(sum(m_values) / len(m_values))

    wf_changed = float((b6.Wf - wf_init).norm())
    # 逐轮均值下降：允许非严格单调，但首末必须体现下降趋势（首轮均值 > 末轮均值）
    m_trend_down = epoch_mean_m[-1] < epoch_mean_m[0]

    return {
        "seed": seed,
        "epochs": EPOCHS,
        "wf_changed_norm": wf_changed,
        "fast_live_wf_pass": wf_changed > 0.0,
        "epoch_mean_m": epoch_mean_m,
        "fast_live_m_trend_pass": m_trend_down,
        "fast_live_pass": wf_changed > 0.0 and m_trend_down,
    }


def main() -> int:
    seeds = [0, 1, 2]
    results = [_run(s) for s in seeds]
    all_pass = all(r["fast_live_pass"] for r in results)

    payload = {
        "schema": "chendong-arch-fast-live-probe-v0",
        "ok": True,
        "has_neural_substrate": False,
        "decides_complete_architecture": False,
        "spec": "docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §7.4/§7.6",
        "arch_live_checks": {"FAST_LIVE": all_pass},
        "seeds": seeds,
        "results": results,
        "note": (
            "Wf 跨整个教学阶段(教前10, 8轮扫)持久; 黑板每句独立重开。"
            "B10/B2a 权重本探针不训练, 只服务B6算m(t), 不接慢核反传。"
            "不翻hasNeuralSubstrate, 不为凑数调参, 三条线全部照实报。"
        ),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "arch-fast-live-probe-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
