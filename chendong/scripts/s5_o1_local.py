"""O1 · 三张表（字突触 B2a / 读出 B10 / 命题突触 Wp）改走记分表，不走 Adam。

裁定格式与已在跑的 B6 Wf 完全一致（`s5_arch_blackboard.B6FastLayer.local_update`）：
    e ← γ·e + σ(下一层膜电位) ⊗ 前一层脉冲        （post 在前、pre 在后）
    W ← clip(W + η·m·e, −1, +1)
其中 m = 2·softmax(累计的 20 类分数)[正确类] − 1，γ = GAMMA_ELIGIBILITY = 0.8，
η = ETA_FAST = 0.02。偏置不动。考试时 m = 0。

三处外积的「哪一路脉冲、哪一路膜电位」见
docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 6 条（O1），2026-10-04 补写：
  字突触 B2a：pre = 本句 idf 加权字独热 x_E，post = σ(B5 慢核膜电位)
  读出 B10  ：pre = B9 广播 r64，            post = σ(B10 LIF 膜电位)
  命题突触 Wp：pre = 槽内容 s，              post = σ(B14 LIF_p 膜电位)

本模块只做局部规则，不碰前向。哪个开关打开，就只更新哪张表；其余表仍走原 Adam。
"""
from __future__ import annotations

import torch

from s5_arch_blackboard import GAMMA_ELIGIBILITY, ETA_FAST


class O1Local:
    """三张表的记分表状态与局部更新。传 None 的块表示这一臂不改它。"""

    def __init__(
        self,
        stage1=None,
        readout=None,
        proposition=None,
        outer=None,
        gamma: float = GAMMA_ELIGIBILITY,
        eta: float = ETA_FAST,
    ) -> None:
        self.stage1 = stage1
        self.readout = readout
        self.proposition = proposition
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.e_syn = None if stage1 is None else torch.zeros(
            stage1.syn.weight.shape[1], stage1.syn.weight.shape[0]
        )  # [post=64, pre=表长]，与 e = σ(膜电位) ⊗ 字独热 一致
        self.e_readout = None if readout is None else torch.zeros_like(readout.fc.weight)
        self.e_prop = None if proposition is None else torch.zeros_like(proposition.Wp.weight)
        self.readout_freeze_rows = None  # 阶段二冻读出旧类行：这里按行屏蔽（局部规则没有梯度可冻）
        # O4：停机突触 Wh[1,8] 的记分表 e_h。形状与 Wh.weight 相同（post=1, pre=8）。
        self.outer = outer
        self.e_halt = None if outer is None else torch.zeros_like(outer.Wh.weight)
        self.halt_third = "m2t1"  # 停机第三因子 m_h = 2·目标 − 1（目标∈{0,1}，与类别 m 同形）

    # --- 记分表推进（不反传） ---
    def touch_syn(self, x_E: torch.Tensor, sig_mem5: torch.Tensor) -> None:
        """x_E: [N] idf 加权字独热；sig_mem5: [64] σ(B5 膜电位)。e_E = σ(mem5) ⊗ x_E。"""
        if self.e_syn is None:
            return
        sig = sig_mem5.detach().reshape(-1)
        x = x_E.detach().reshape(-1)
        outer = sig.unsqueeze(1) @ x.unsqueeze(0)  # [64, N]
        self.e_syn.mul_(self.gamma).add_(outer)

    def touch_readout(self, r64: torch.Tensor, sig_mem10: torch.Tensor) -> None:
        """r64: [64]；sig_mem10: [20]。e_10 = σ(mem10) ⊗ r64。"""
        if self.e_readout is None:
            return
        sig = sig_mem10.detach().reshape(-1)
        r = r64.detach().reshape(-1)
        outer = sig.unsqueeze(1) @ r.unsqueeze(0)  # [20, 64]
        self.e_readout.mul_(self.gamma).add_(outer)

    def touch_prop(self, s64: torch.Tensor, sig_mem_p: torch.Tensor) -> None:
        """s64: [64] 槽内容；sig_mem_p: [64]。e_p = σ(mem_p) ⊗ s。"""
        if self.e_prop is None:
            return
        sig = sig_mem_p.detach().reshape(-1)
        s = s64.detach().reshape(-1)
        outer = sig.unsqueeze(1) @ s.unsqueeze(0)  # [64, 64]
        self.e_prop.mul_(self.gamma).add_(outer)

    def touch_halt(self, h_k: torch.Tensor, sig_mem_h: torch.Tensor) -> None:
        """h_k: [8]；sig_mem_h: [1]。e_h = σ(mem_h) ⊗ h_k。"""
        if self.e_halt is None:
            return
        sig = sig_mem_h.detach().reshape(-1)
        h = h_k.detach().reshape(-1)
        outer = sig.unsqueeze(1) @ h.unsqueeze(0)  # [1, 8]
        self.e_halt.mul_(self.gamma).add_(outer)

    # --- 同拍改权（m = 0 时不动） ---
    def apply_syn(self, m_t: float) -> None:
        if self.e_syn is None or m_t == 0.0:
            return
        with torch.no_grad():
            self.stage1.syn.weight.add_(self.eta * m_t * self.e_syn.t())
            self.stage1.syn.weight.clamp_(-1.0, 1.0)
            self.stage1.syn.weight[0].zero_()  # <unk> 行固定

    def apply_readout(self, m_t: float) -> None:
        if self.e_readout is None or m_t == 0.0:
            return
        with torch.no_grad():
            delta = self.eta * m_t * self.e_readout
            if self.readout_freeze_rows:
                delta[self.readout_freeze_rows, :] = 0.0
            self.readout.fc.weight.add_(delta)
            self.readout.fc.weight.clamp_(-1.0, 1.0)

    def apply_prop(self, m_t: float) -> None:
        if self.e_prop is None or m_t == 0.0:
            return
        with torch.no_grad():
            self.proposition.Wp.weight.add_(self.eta * m_t * self.e_prop)
            self.proposition.Wp.weight.clamp_(-1.0, 1.0)

    def apply_halt(self, target: float) -> None:
        """停机第三因子 m_h = 2·目标 − 1（目标 0/1）。目标 0.5 时不动。"""
        if self.e_halt is None:
            return
        m_h = 2.0 * float(target) - 1.0
        if m_h == 0.0:
            return
        with torch.no_grad():
            self.outer.Wh.weight.add_(self.eta * m_h * self.e_halt)
            self.outer.Wh.weight.clamp_(-1.0, 1.0)

    # --- 便利：三张全改（O1_all 臂） ---
    def apply_all(self, m_t: float) -> None:
        self.apply_syn(m_t)
        self.apply_readout(m_t)
        self.apply_prop(m_t)
