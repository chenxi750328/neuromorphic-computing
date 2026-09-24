#!/usr/bin/env python3
"""完备架构 B1a→B15 全套接成一次真训练：阶段一（教前10），出①号数。

不是六条自检各自独立验证，是把它们全部串起来跑同一条流水线：
B1a/B2a/B3(ArchStage1) → B4(latency) → B5/B6/B7/B8/B9/B10(blackboard) →
B14/B15(外层循环) → 睡眠回灌(consolidate)。

本轮只做阶段一（教前10条，8遍扫），配套并排哈希基准①，暂不做阶段二/EWC/
旧行冻结（那是下一步）。不改 s5_encode.py / s5_substrate.py / s5_slow_fast.py /
chendong_pack_jia.py。不翻 hasNeuralSubstrate。三数不预设结论，照实报。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import torch
import torch.optim as optim
from torch.nn import functional as F

from _paths import OUTBOX
from chendong_exam_facts import _acc, _facts, _train
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_consolidate import run_dual_track_consolidation, TOP_K as CONSOL_TOP_K
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_substrate import SmallLifReadout
from s5_vocab import build_vocab

EPOCHS = 8
N_CLS = 20


def _acc_full_arch(stage1, b6, b10, b14, b15, rows: list[dict], field: str) -> float:
    if not rows:
        return 0.0
    device = torch.device("cpu")
    hit = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec[field], device)
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb, y=None, teach=False, k_loop=6
        )
        pred = int(out["final_logits"].argmax(dim=-1).item())
        if pred == int(rec["label"]):
            hit += 1
    return hit / len(rows)


def _fresh_hash(seed: int, device: torch.device) -> tuple[SmallLifReadout, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    net = SmallLifReadout(n_cls=N_CLS).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    return net, opt


def run_stage1(seed: int) -> dict:
    torch.manual_seed(seed)
    rows = _facts()
    first = rows[:10]
    vocab = build_vocab([r["teach"] for r in rows])

    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    torch.manual_seed(seed)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()

    opt_wp = optim.Adam(
        list(stage1.syn.parameters()) + list(b10.parameters()) + list(b14.Wp.parameters()), lr=3e-3
    )
    opt_wh = optim.Adam(b15.Wh.parameters(), lr=1e-2)

    device = torch.device("cpu")
    write_log: list[dict] = []
    k_stops: list[int] = []
    stop_reasons: list[str] = []

    for _epoch in range(EPOCHS):
        for rec in first:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            out = run_outer_loop(
                v,
                b6,
                b10,
                b14,
                b15,
                lambda: make_b5_lif(beta=0.9),
                bb,
                y=int(rec["label"]),
                teach=True,
                k_loop=6,
                train_wp_opt=opt_wp,
                train_wh_opt=opt_wh,
                update_wg=True,
                write_log=write_log,
            )
            k_stops.append(out["k_stop"])
            stop_reasons.append(out["stop_reason"])

    exam_first_pre_consolidate = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")

    # 阶段末睡眠回灌（§7.5）：write_log 现已从 run_outer_loop 透传收集，
    # 之前"本轮未接"的缺口在此补上。双轨记账：gate 轨验收数不含回灌增益，
    # diag 轨改动只进诊断栏，不进①号过门判据。
    consol = run_dual_track_consolidation(b10, write_log)
    b10.load_state_dict(consol["gate_state"])  # 显式确认 exam_first 走 gate 轨（未回灌）

    exam_first = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")
    assert abs(exam_first - exam_first_pre_consolidate) < 1e-9, (
        "gate 轨 exam_first 应与回灌前一致（consol_state 未正确恢复）"
    )

    # diag 轨只为诊断栏看回灌增益/掉分，不进①号过门判据
    b10.load_state_dict(consol["diag_state"])
    exam_first_diag_after_consolidate = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")
    b10.load_state_dict(consol["gate_state"])  # 用完立刻切回 gate 轨，避免污染下一 seed

    # 并排哈希基准①（同 seed 同协议）
    net_hash, opt_hash = _fresh_hash(seed, device)
    _train(net_hash, opt_hash, first, "teach", device, EPOCHS)
    hash_exam_first = _acc(net_hash, first, "exam", device)

    return {
        "seed": seed,
        "exam_first_full_arch": exam_first,
        "exam_first_hash_paired": hash_exam_first,
        "line1_pass": exam_first >= hash_exam_first,
        "k_stop_distribution": sorted(set(k_stops)),
        "stop_reason_counts": {r: stop_reasons.count(r) for r in set(stop_reasons)},
        "vocab_size": vocab.size,
        "consolidate": {
            "write_log_entries": len(write_log),
            "consol_live_pass": consol["consol_live_pass"],
            "n_entries_used": consol["consolidation"].get("n_entries", 0),
            "top_k_cap": CONSOL_TOP_K,
            "total_kl": consol["consolidation"].get("total_kl"),
            "diag_exam_first_after_replay": exam_first_diag_after_consolidate,
            "note": "diag_exam_first_after_replay 只是回灌增益诊断栏，不进①号过门判据（exam_first 走 gate 轨）",
        },
    }


def main() -> int:
    seeds = [0, 1, 2]
    results = [run_stage1(s) for s in seeds]

    payload = {
        "schema": "chendong-n0-full-arch-train-v0",
        "ok": True,
        "has_neural_substrate": False,
        "decides_complete_architecture": False,
        "stage": "阶段一（教前10条）+阶段末睡眠回灌已接；阶段二/EWC/旧行冻结未接，下一步做",
        "spec": "docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §7.6",
        "seeds": seeds,
        "results": results,
        "note": (
            "第一次把B1a-B15+巩固串成一条真训练流水线跑①号数（不是六条自检"
            "各自独立验证）。本轮补上此前标注的缺口：write_log 已从"
            "run_outer_loop 透传（s5_arch_outer_loop.py），阶段末睡眠回灌"
            "（run_dual_track_consolidation）已接进阶段一，双轨记账——①号"
            "exam_first 走 gate 轨（不含回灌增益），diag_exam_first_after_replay"
            "只进 results[].consolidate 诊断栏，不进过门判据。三数仍只出①，"
            "②③要接阶段二才有。"
            "不改s5_encode.py/s5_substrate.py/s5_slow_fast.py/chendong_pack_jia.py。"
            "不翻hasNeuralSubstrate，不预设结论。"
        ),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "n0-full-arch-train-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
