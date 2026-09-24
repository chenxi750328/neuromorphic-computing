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
LAMBDA_EWC = 100.0  # 同 chendong_n0_train.py 已批用值，不是新常数
OLD_ROWS = range(0, 10)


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
    first, second = rows[:10], rows[10:]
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

    # --- 阶段二（G4 已批手段：旧行冻结 + EWC，继续在同一张网上打开更新，不重开）---
    # Fisher 用第一阶段结束后的当前权重、对教前10（first）的 CE loss 梯度平方算，
    # teach=False：不触发 Wf/Wg 的同拍局部规则，只借这条前向拿可反传的 final_logits。
    named_ewc = {
        "syn": stage1.syn.weight,
        "b10.fc.weight": b10.fc.weight,
        "b10.fc.bias": b10.fc.bias,
        "b14.Wp.weight": b14.Wp.weight,
    }
    fisher = {n: torch.zeros_like(p) for n, p in named_ewc.items()}
    for rec in first:
        for p in named_ewc.values():
            p.grad = None
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["teach"], device)
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=int(rec["label"]), teach=False, k_loop=6,
        )
        loss = F.cross_entropy(out["final_logits"], torch.tensor([int(rec["label"])]))
        loss.backward()
        for n, p in named_ewc.items():
            if p.grad is not None:
                fisher[n] = fisher[n] + p.grad.detach() ** 2
    for n in fisher:
        fisher[n] = fisher[n] / max(len(first), 1)
    theta_star = {n: p.detach().clone() for n, p in named_ewc.items()}
    opt_wp.zero_grad(set_to_none=True)  # fisher 那趟 backward 留下的 .grad 用完就清

    b10.freeze_fc_rows(OLD_ROWS)  # 旧类输出行冻结：从此往后 b10.fc 对旧10类的梯度恒为0

    write_log_stage2: list[dict] = []
    for _epoch in range(EPOCHS):
        for rec in second:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            run_outer_loop(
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
                write_log=write_log_stage2,
                ewc={"fisher": fisher, "theta_star": theta_star, "lambda": LAMBDA_EWC, "named_params": named_ewc},
            )

    exam_second = _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam")
    retest_first = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")

    # 并排哈希顺序学基准②③（同 seed 同协议，无旧行冻结/EWC，纯顺序训练当基准）
    net_hash_seq, opt_hash_seq = _fresh_hash(seed, device)
    _train(net_hash_seq, opt_hash_seq, first, "teach", device, EPOCHS)
    _train(net_hash_seq, opt_hash_seq, second, "teach", device, EPOCHS)
    hash_exam_second = _acc(net_hash_seq, second, "exam", device)
    hash_retest_first = _acc(net_hash_seq, first, "exam", device)

    return {
        "seed": seed,
        "exam_first_full_arch": exam_first,
        "exam_first_hash_paired": hash_exam_first,
        "line1_pass": exam_first >= hash_exam_first,
        "exam_second_full_arch": exam_second,
        "exam_second_hash_paired": hash_exam_second,
        "line2_pass": exam_second > hash_exam_second,
        "retest_first_full_arch": retest_first,
        "retest_first_hash_paired": hash_retest_first,
        "line3_pass": retest_first > hash_retest_first,
        "lambda_ewc": LAMBDA_EWC,
        "stage2_write_log_entries": len(write_log_stage2),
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
        "stage": "阶段一+阶段末睡眠回灌+阶段二(旧行冻结+EWC)全接，①②③三数首次一起出",
        "spec": "docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §7.6",
        "seeds": seeds,
        "results": results,
        "note": (
            "第一次把B1a-B15+巩固+阶段二串成一条真训练流水线，①②③三数首次一起"
            "出（此前只有①）。阶段二：Fisher 用阶段一结束后当前权重对教前10算"
            "（teach=False，不碰Wf/Wg局部规则），冻b10旧10类输出行，教后10用"
            "EWC(λ=100，同chendong_n0_train.py已批值)继续在同一套权重上训练"
            "（不重开网络），G4\"旧行冻结+EWC已批手段\"字面落地。②③并排哈希基准"
            "为无冻结/EWC的纯顺序训练（同chendong_n0_train.py的hash_seq）。"
            "三数不预设结论，照实报，不因为想让它过就调判据。"
            "不改s5_encode.py/s5_substrate.py/s5_slow_fast.py/chendong_pack_jia.py。"
            "不翻hasNeuralSubstrate。"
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
