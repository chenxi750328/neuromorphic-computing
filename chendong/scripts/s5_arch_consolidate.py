"""读出对照和整理。读出对照只改 B10，不改 B2a、不改 Wf。整理也只改读出，改动留下。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md「运行原理」。

每个教学阶段跑完之后：
1. 从本阶段黑板写日志里取 score 最高的 8 条槏快照（只有向量，无原文无标签）
2. 每条快照走 B10 得到当前 logits；目标是该快照当时被广播时产生的 logits
3. loss = KL(当前‖当时)，Adam lr=1e-4，走 1 步
4. 只改 B10 读出突触

双轨记账：gate 轨执行后从快照恢复 B10（验收三数不含回灌增益）；diag 轨执行并
保留（增益只进诊断栏）。CONSOL-LIVE：diag 轨与 gate 轨的 B10 权重必须不同。
"""
from __future__ import annotations

import copy

import torch
from torch.nn import functional as F

from s5_arch_blackboard import B10Readout

TOP_K = 8
CONSOL_LR = 1e-4


def _b10_logits_for_r64(b10: B10Readout, r64: torch.Tensor, t_steps: int = 8) -> torch.Tensor:
    mem = b10.init_state()
    acc = torch.zeros(1, b10.fc.out_features)
    flat = r64.reshape(-1)
    for _ in range(t_steps):
        spk, mem = b10.step(flat, mem)
        acc = acc + spk
    return acc


def consolidate_step(b10: B10Readout, write_log: list[dict], top_k: int = TOP_K, lr: float = CONSOL_LR) -> dict:
    """真跑一步 KL 自蒸馏，就地改 b10（调用方自己决定要不要事后恢复）。

    阶段二教学会冻住读出第 0–9 行。那只约束教后 10 条时的交叉熵。
    回灌改的是整份读出，这一步先摘掉冻结钩子，做完再挂回去。
    """
    if not write_log:
        return {"skipped": True, "reason": "empty_write_log", "n_entries": 0}

    frozen = list(getattr(b10, "_frozen_rows", []) or [])
    b10.unfreeze_fc_rows()
    try:
        top = sorted(write_log, key=lambda e: -e["score"])[:top_k]
        opt = torch.optim.Adam(b10.parameters(), lr=lr)
        opt.zero_grad(set_to_none=True)

        total_kl = torch.zeros(())
        for entry in top:
            r64 = entry["vec64"]
            then_logits = entry["logits_at_broadcast"].detach()
            cur_logits = _b10_logits_for_r64(b10, r64)
            # KL(当前 ‖ 当时)。当时是日志里记下的读出，不参与反传。
            p = F.softmax(cur_logits, dim=-1)
            log_p = F.log_softmax(cur_logits, dim=-1)
            log_q = F.log_softmax(then_logits, dim=-1)
            kl = (p * (log_p - log_q)).sum()
            total_kl = total_kl + kl

        total_kl.backward()
        opt.step()
    finally:
        if frozen:
            b10.freeze_fc_rows(frozen)

    return {
        "skipped": False,
        "n_entries": len(top),
        "total_kl": float(total_kl.detach()),
    }


def run_dual_track_consolidation(b10: B10Readout, write_log: list[dict]) -> dict:
    """gate 轨执行后恢复；diag 轨执行并保留。返回两轨 B10 state_dict 供 CONSOL-LIVE 核对。"""
    b10_before_state = copy.deepcopy(b10.state_dict())

    result = consolidate_step(b10, write_log)  # 就地改 b10，此刻它已是「diag 轨」的状态
    diag_state = copy.deepcopy(b10.state_dict())

    b10.load_state_dict(b10_before_state)  # 恢复成「gate 轨」（验收不含回灌增益）
    gate_state = copy.deepcopy(b10.state_dict())

    weights_differ = any(
        not torch.allclose(gate_state[k], diag_state[k]) for k in gate_state
    )

    return {
        "consolidation": result,
        "gate_state": gate_state,
        "diag_state": diag_state,
        "consol_live_pass": weights_differ,
    }


def _logged_logits(vec: torch.Tensor, write_log: list[dict]) -> torch.Tensor | None:
    """同一条槽在日志里的当时读出。后来的记录覆盖先前的。对不上就没有目标。"""
    found = None
    flat = vec.reshape(-1)
    for entry in write_log:
        logged = entry["vec64"].reshape(-1)
        if logged.shape == flat.shape and torch.allclose(logged, flat):
            found = entry["logits_at_broadcast"]
    return found


def consolidate_kept(b6, b10: B10Readout, blackboard, write_log: list[dict], lif5_factory, lr: float = CONSOL_LR) -> dict:
    """整理：一句停后、下一句前。仍亮的槽从 B4 走慢核 8 拍，只改读出，改动留下。

    不读原文，不读标签。不改字突触、Wf、Wg、Wp、Wh。没有标签，快层不改。
    这不是读出对照：读出对照把槽直接送进读出，而且验收那份会改回去。
    """
    from s5_arch_blackboard import Blackboard, run_one_sample_tick_loop

    chosen: list[tuple[float, torch.Tensor, torch.Tensor]] = []
    n_slots = int(blackboard.slot_active.shape[0])
    for idx in range(n_slots):
        if not bool(blackboard.slot_active[idx]):
            continue
        vec = blackboard.slot_vec[idx, :64].detach().clone()
        then_logits = _logged_logits(vec, write_log)
        if then_logits is None:
            continue
        chosen.append((float(blackboard.slot_score[idx]), vec, then_logits.detach()))
    chosen.sort(key=lambda item: -item[0])
    chosen = chosen[:TOP_K]
    if not chosen:
        return {"skipped": True, "n_entries": 0, "kept": True}

    frozen = list(getattr(b10, "_frozen_rows", []) or [])
    b10.unfreeze_fc_rows()
    try:
        opt = torch.optim.Adam(b10.parameters(), lr=lr)
        opt.zero_grad(set_to_none=True)
        total_kl = torch.zeros(())
        for _score, vec, then_logits in chosen:
            out = run_one_sample_tick_loop(
                vec.view(1, -1),
                b6,
                b10,
                Blackboard(),
                lif5_factory(),
                y=None,
                t_steps=8,
                teach=False,
                write_log=None,
            )
            cur = out["acc10_logits"]
            p = F.softmax(cur, dim=-1)
            log_p = F.log_softmax(cur, dim=-1)
            log_q = F.log_softmax(then_logits, dim=-1)
            total_kl = total_kl + (p * (log_p - log_q)).sum()
        total_kl.backward()
        opt.step()
    finally:
        if frozen:
            b10.freeze_fc_rows(frozen)
    return {
        "skipped": False,
        "n_entries": len(chosen),
        "kept": True,
        "total_kl": float(total_kl.detach()),
    }


def consolidate_sentence(b6, b10: B10Readout, blackboard, write_log: list[dict], lr: float = CONSOL_LR) -> dict:
    """教学脚本在一句结束后调用。只使用这一句新写下的日志。"""
    from s5_b4_latency import make_b5_lif

    return consolidate_kept(
        b6, b10, blackboard, write_log, lambda: make_b5_lif(beta=0.9), lr=lr
    )
