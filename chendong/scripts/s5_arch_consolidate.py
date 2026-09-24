"""睡眠回灌（会上裁定补上的一步）：只改 B10，不改 B2a、不改 Wf。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §7.5。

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
    for _ in range(t_steps):
        spk, mem = b10.step(r64.unsqueeze(0) if r64.dim() == 1 else r64, mem)
        acc = acc + spk
    return acc


def consolidate_step(b10: B10Readout, write_log: list[dict], top_k: int = TOP_K, lr: float = CONSOL_LR) -> dict:
    """真跑一步 KL 自蒸馏，就地改 b10（调用方自己决定要不要事后恢复）。"""
    if not write_log:
        return {"skipped": True, "reason": "empty_write_log", "n_entries": 0}

    top = sorted(write_log, key=lambda e: -e["score"])[:top_k]
    opt = torch.optim.Adam(b10.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)

    total_kl = torch.zeros(())
    for entry in top:
        r64 = entry["vec64"]
        target_logits = entry["logits_at_broadcast"]
        cur_logits = _b10_logits_for_r64(b10, r64)
        cur_log_probs = F.log_softmax(cur_logits, dim=-1)
        target_probs = F.softmax(target_logits, dim=-1)
        kl = F.kl_div(cur_log_probs, target_probs, reduction="batchmean")
        total_kl = total_kl + kl

    total_kl.backward()
    opt.step()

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
