#!/usr/bin/env python3
"""FAST-LIVE 自检 v2：接慢核反传训 B2a/B10，同时局部规则训 Wf。

v1（本探针上一版跑过）：只让 Wf 走局部规则，B2a/B10 不训，结果**惊讶 1−p 首末均值**
2/3 种子不降反升——如实报未过，猜测原因是分类能力没提升。本版验证这个猜测：
加 Adam 训 B2a(ArchStage1.syn) + B10(fc)，CE loss 在 8 拍走完的累计 logits 上算
一次（BPTT，同 C1 粒度），每句一次 backward+step。

技术难点（已验证解决）：Wf 在 tick 循环内被 `local_update` 就地改（in-place），
若不隔离会让 PyTorch 在对 acc10 做 backward 时报错「a leaf/tensor used in-place」。
处理：Wf 参与 wf_in 计算前先 `.detach()` 一份只读快照喂给图（Wf 本身
requires_grad=False，detach 只是为保险，避免版本号触发的就地修改检测报错），
真正的就地修改只发生在 `local_update`，且发生在这一拍反传所需的计算已经用掉
之后，不影响后续拍的图（各拍各自新建计算子图，backward 在 8 拍全部走完后一次
性对本句 loss 做）。

不改 s5_encode.py / s5_substrate.py / s5_slow_fast.py / chendong_pack_jia.py。
不翻 hasNeuralSubstrate。不为凑数调参，三条线仍照实报。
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


def _strict_down(vals: list[float]) -> bool:
    """官方 `_six_checks` 同型的强尺：逐遍**严格**下降（零容差）。"""
    return len(vals) >= 2 and all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))


def _endpoint_down(vals: list[float]) -> bool:
    """旧宽松诊断（弱尺）：只要求**首末均值**下降，允许中段反弹。"""
    return len(vals) >= 2 and vals[-1] < vals[0]


def _run(seed: int, train_readout: bool = True) -> dict:
    torch.manual_seed(seed)
    rows = _facts()
    first = rows[:10]
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)

    b6 = B6FastLayer()  # 跨整个教学阶段持久
    b10 = B10Readout()
    wf_init = b6.Wf.clone()

    opt = None
    if train_readout:
        opt = torch.optim.Adam(
            list(stage1.syn.parameters()) + list(b10.parameters()), lr=3e-3
        )

    epoch_mean_m: list[float] = []
    epoch_ce_loss: list[float] = []
    device = torch.device("cpu")

    for _epoch in range(EPOCHS):
        m_values: list[float] = []
        ce_values: list[float] = []
        for rec in first:
            bb = Blackboard()  # 黑板每句独立重开，不与 Wf 混
            lif5 = make_b5_lif(beta=0.9)
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            stats = run_one_sample_tick_loop(
                v, b6, b10, bb, lif5, y=int(rec["label"]), t_steps=8, teach=True
            )
            logits = stats["acc10_logits"]
            y = int(rec["label"])
            m_sentence = float(1.0 - torch.softmax(logits, dim=-1)[0, y])
            m_values.append(m_sentence)

            if opt is not None:
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor([y]))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                ce_values.append(float(loss.detach()))
        epoch_mean_m.append(sum(m_values) / len(m_values))
        if ce_values:
            epoch_ce_loss.append(sum(ce_values) / len(ce_values))

    wf_changed = float((b6.Wf - wf_init).norm())
    # 设计稿 §L78/§1432：FAST-LIVE = 「惊讶 1−p 逐遍下降」，与官方 `_six_checks` 同尺（严格单调）。
    # 本探针早期只判「首末趋势」，与官方零容差严格判据**不是同一把尺**（对同一量可给出相反结论）。
    # 现**双尺并露**：`fast_live_pass` 取官方严格尺；`fast_live_endpoint_pass` 保留旧宽松诊断。
    strict_down = _strict_down(epoch_mean_m)
    endpoint_down = _endpoint_down(epoch_mean_m)

    return {
        "seed": seed,
        "epochs": EPOCHS,
        "trained_b2a_b10": train_readout,
        "wf_changed_norm": wf_changed,
        "fast_live_wf_pass": wf_changed > 0.0,
        "surprise_epoch_means": epoch_mean_m,
        "epoch_ce_loss": epoch_ce_loss,
        "fast_live_endpoint_pass": endpoint_down,
        "fast_live_strict_pass": strict_down,
        "fast_live_pass": wf_changed > 0.0 and strict_down,
    }


def main() -> int:
    seeds = [0, 1, 2]
    results = [_run(s, train_readout=True) for s in seeds]
    all_pass = all(r["fast_live_pass"] for r in results)
    all_endpoint = all(r["fast_live_endpoint_pass"] for r in results)

    payload = {
        "schema": "chendong-arch-fast-live-probe-v0",
        "ok": True,
        "has_neural_substrate": False,
        "decides_complete_architecture": False,
        "spec": "docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §7.4/§7.6",
        "arch_live_checks": {"FAST_LIVE": all_pass},
        "arch_live_checks_endpoint_weak": {"FAST_LIVE": all_endpoint},
        "criterion_note": (
            "FAST-LIVE 双尺并露：`arch_live_checks`=官方同型严格尺（惊讶 1−p 逐遍严格下降，"
            "阶段一；零容差），`arch_live_checks_endpoint_weak`=旧宽松尺（首末均值下降）。"
            "两者对同一量可给相反结论，勿混读；官方过门只认严格尺（`_six_checks`）。"
        ),
        "seeds": seeds,
        "results": results,
        "note": (
            "Wf 跨整个教学阶段(教前10, 8轮扫)持久; 黑板每句独立重开。"
            "B2a(ArchStage1.syn)+B10(fc) 接慢核反传(CE+Adam lr=3e-3), 每句8拍走完"
            "backward一次(同C1粒度)。不翻hasNeuralSubstrate, 不为凑数调参, "
            "三条线全部照实报。"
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
