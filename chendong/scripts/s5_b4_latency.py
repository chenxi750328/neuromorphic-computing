"""B4 脉冲编码器：latency 单脉冲，写死规格，不用泊松。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §3.3。

    输入：v ∈ R^64，来自 B3，已 L2 归一化
    1. u_i = |v_i| / (max_j |v_j| + 1e-8)
    2. t_i = round((1 − u_i) × (T − 1))          # 最强的维第0拍发，最弱第7拍发
    3. 前向：第 t_i 拍注入 sign(v_i)·g，其余7拍该维为0
    4. 反向：该拍注入对 v_i 的偏导按 g 直通（straight-through）；t_i 当常数不求导

自检 T-INFO：8 拍输入序列沿时间轴逆序后重跑，下游分数必须发生变化。
"""
from __future__ import annotations

import torch

# snntorch Leaky 的发放条件是严格 `mem > threshold`（非 >=）。B4 注入幅值恰好等于
# g=1.0，若下游 LIF 用默认 threshold=1.0，mem 精确等于阈值时永不发放——这是浮点
# 边界问题，不是设计常数错。用极小 epsilon 把阈值下调，保持 g=1.0 的配平结论不变。
B5_THRESHOLD_EPS = 1e-6


def make_b5_lif(beta: float = 0.9):
    """B5 慢核 LIF：接收 B4 的单脉冲直接注入（幅值恰配阈值），阈值须减去极小 epsilon
    才能真正发放，否则 mem==threshold 时 snntorch 判定不发放，慢核永远输出全零。
    """
    import snntorch as snn

    return snn.Leaky(beta=beta, threshold=1.0 - B5_THRESHOLD_EPS)


def latency_ticks(v: torch.Tensor, t_steps: int = 8) -> torch.Tensor:
    """按幅值算每维的发放拍 t_i（整数，不参与反传）。v: [..., 64] -> ticks: [..., 64] long。"""
    with torch.no_grad():
        u = v.abs() / (v.abs().amax(dim=-1, keepdim=True) + 1e-8)
        ticks = torch.round((1.0 - u) * (t_steps - 1)).long()
    return ticks


def latency_encode(v: torch.Tensor, t_steps: int = 8, g: float = 1.0) -> torch.Tensor:
    """v: [B, 64] -> spikes: [T, B, 64]，t_i 拍注入 sign(v_i)*g，straight-through 直通。"""
    if v.dim() == 1:
        v = v.unsqueeze(0)
    batch, d = v.shape
    ticks = latency_ticks(v, t_steps)  # [B, d]，无梯度

    hard = torch.zeros(t_steps, batch, d, dtype=v.dtype, device=v.device)
    soft = torch.zeros(t_steps, batch, d, dtype=v.dtype, device=v.device)

    sign_val = torch.sign(v) * g  # [B, d]，硬值（前向用）
    straight_val = v * g  # [B, d]，直通值（反传用，对 v_i 的偏导恒为 g）

    for t in range(t_steps):
        mask = ticks == t  # [B, d] bool
        hard[t] = torch.where(mask, sign_val, hard[t])
        soft[t] = torch.where(mask, straight_val, soft[t])

    # 前向数值 = hard；反传梯度只经 soft（straight-through）
    out = soft + (hard - soft).detach()
    return out


def slow_core_forward(spikes: torch.Tensor, lif, t_steps: int = 8) -> torch.Tensor:
    """B5：spikes [T, B, 64] 依次注入 LIF，返回 8 拍脉冲计数 [B, 64]。"""
    mem = lif.init_leaky()
    acc = 0
    for t in range(t_steps):
        spk, mem = lif(spikes[t], mem)
        acc = acc + spk
    return acc
