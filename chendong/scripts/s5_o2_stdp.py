"""O2 · 快层 Wf 改两因子脉冲时序依赖（trace STDP），不看对错、不看标签。

规则见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 8 条（O2，2026-10-04 补写）：
    pre = 慢核脉冲 s1（B5）；post = 快层脉冲 sf（B6）
    pre_trace  ← γ·pre_trace  + s1
    post_trace ← γ·post_trace + sf
    Wf ← clip(Wf + A₊·(sf ⊗ pre_trace) − A₋·(post_trace ⊗ s1), −1, +1)

当拍用**上一拍**的迹改权，再衰减累加本拍脉冲。下标约定同 Wf 的 `[post, pre]`。
常数不新编：γ=GAMMA_ELIGIBILITY=0.8，A₊=A₋=ETA_FAST=0.02，裁到 ±1。
"""
from __future__ import annotations

import torch

from s5_arch_blackboard import B6FastLayer, GAMMA_ELIGIBILITY, ETA_FAST


class O2Stdp:
    """作用在 B6 快层 Wf 上的两因子 STDP。"""

    def __init__(
        self,
        b6: B6FastLayer,
        gamma: float = GAMMA_ELIGIBILITY,
        a_plus: float = ETA_FAST,
        a_minus: float = ETA_FAST,
    ) -> None:
        self.b6 = b6
        self.gamma = float(gamma)
        self.a_plus = float(a_plus)
        self.a_minus = float(a_minus)
        n = b6.Wf.shape[0]
        self.pre_trace = torch.zeros(n)
        self.post_trace = torch.zeros(n)

    def reset_traces(self) -> None:
        """一句开始时清零迹。迹不跨句累加（O2 不在设计里登记为跨句状态）。"""
        self.pre_trace.zero_()
        self.post_trace.zero_()

    def step(self, s1: torch.Tensor, sf: torch.Tensor) -> None:
        """一拍：用旧迹改 Wf，再更新迹。pre=s1（B5），post=sf（B6）。"""
        pre = s1.detach().reshape(-1)
        post = sf.detach().reshape(-1)
        ltp = post.unsqueeze(1) @ self.pre_trace.unsqueeze(0)   # [post, pre]：pre 先发 → 加强
        ltd = self.post_trace.unsqueeze(1) @ pre.unsqueeze(0)   # [post, pre]：post 先发 → 减弱
        with torch.no_grad():
            self.b6.Wf.add_(self.a_plus * ltp - self.a_minus * ltd)
            self.b6.Wf.clamp_(-1.0, 1.0)
        self.pre_trace = self.gamma * self.pre_trace + pre
        self.post_trace = self.gamma * self.post_trace + post
