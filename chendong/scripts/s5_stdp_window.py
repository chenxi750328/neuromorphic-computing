"""STDP（设计稿第 14 条）：显式有限时间窗的脉冲配对 STDP。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 14 条（2026-10-04 补写）：

- 与现在这条相同，不增块。想改的是突触**按脉冲先后**更新，不按交叉熵。
- 谁和谁配对：这张网里唯一的**逐拍脉冲对**是 `(pre=慢核脉冲 s1, post=快层脉冲 sf)`，
  作用在 B6 的 **Wf** 上。这与 O2 是**同一个突触对**——本条与 O2 的唯一区别是**窗模型**：
  O2 用无界指数迹（`pre_trace/post_trace`），本条用**显式有限时间窗 W**（经典 pair-based STDP）。
- 时间窗多长：**W**（单位=8 拍里的拍数），本条新加；A₊=A₋=η=0.02（复用），裁到 ±1。
- 配对规则（`[post=j, pre=i]`）：
    对 lag d=1..W：post 在第 t 拍、pre 在第 t−d 拍（pre 先发）→ LTP：`ΔW += A₊·Σ_d post[d:]ᵀ pre[:-d]`
                  pre 在第 t 拍、post 在第 t−d 拍（post 先发）→ LTD：`ΔW −= A₋·Σ_d post[:-d]ᵀ pre[d:]`
  样本跑完（8 拍）结算一次，裁到 ±1。无标签、无 m、无反向。

与 O1（三因子记分表）不同：本条**没有第三因子 m**，只看先后；O2 才是把三因子换成两因子迹的版本。
"""
from __future__ import annotations

import torch

from s5_arch_blackboard import B6FastLayer, ETA_FAST


class StdpWindow:
    def __init__(
        self,
        b6: B6FastLayer,
        window: int = 2,
        a_plus: float = ETA_FAST,
        a_minus: float = ETA_FAST,
    ) -> None:
        self.b6 = b6
        self.window = int(window)
        self.a_plus = float(a_plus)
        self.a_minus = float(a_minus)
        self._pre: list[torch.Tensor] = []   # 每拍 s1>0 的 bool [64]
        self._post: list[torch.Tensor] = []  # 每拍 sf>0 的 bool [64]

    def reset(self) -> None:
        self._pre = []
        self._post = []

    def record(self, s1: torch.Tensor, sf: torch.Tensor) -> None:
        self._pre.append((s1.detach().reshape(-1) > 0).float())
        self._post.append((sf.detach().reshape(-1) > 0).float())

    def apply(self) -> None:
        """8 拍跑完结算一次：按 lag d=1..W 配对，LTP/LTD 写进 Wf。"""
        if not self._pre or self.window <= 0:
            return
        pre = torch.stack(self._pre)    # [T, 64]
        post = torch.stack(self._post)  # [T, 64]
        T = pre.shape[0]
        dW = torch.zeros_like(self.b6.Wf)
        for d in range(1, self.window + 1):
            if d >= T:
                break
            # pre 在前、post 在后 d 拍 → LTP：outer(post[t], pre[t-d])
            dW += self.a_plus * (post[d:].t() @ pre[:-d])
            # post 在前、pre 在后 d 拍 → LTD：outer(post[t-d], pre[t])
            dW -= self.a_minus * (post[:-d].t() @ pre[d:])
        with torch.no_grad():
            self.b6.Wf.add_(dW)
            self.b6.Wf.clamp_(-1.0, 1.0)
