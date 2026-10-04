"""O6 · 长新连接（生长矩阵 G）。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 11 条（O6，2026-10-04 补写）：

- 长到哪一块：B6 快层，加一张与 Wf 同形的**生长矩阵** `G`（[post=64, pre=64]），默认全 0；
  前向 `wf_in = s1 @ (Wf + G).T`。零初值逐值等同只有 Wf。新连接就是往 G 里写字。
- 什么时候长：一条教句跑完外层后，用**这句慢核脉冲计数** `acc1`（B5 每拍脉冲累计，64 维）
  归一成 `v`；对已存的「连接原型」取新奇度 `nov = min_g (1 − cos(v, proto_g))`。
  复用 B8 的 **τ=0.15**（不改），`nov > τ` 才长（太像就挡那一路的同一道门）。第一条没有原型 → 判新。
- 怎么防爆：**容量上限 `cap`**（本条新加）。只数 G 里非零元素；到 cap 就不再长（不替换、
  不分配，简单封顶）。每次生长：取 `v` 的 top-m 慢核单元，在它们两两之间各写一条连接
  `G[i, j] = g0`（j≠i），新连接数 = m(m−1)；不足 cap 时全写，剩多少写多少。
  新长完后，把这条 `v` 记为新的连接原型。
"""
from __future__ import annotations

import torch


class O6Growth:
    def __init__(self, b6, tau: float = 0.15, top_m: int = 4, g0: float = 0.1, cap: int = 256) -> None:
        self.b6 = b6
        self.tau = float(tau)
        self.top_m = int(top_m)
        self.g0 = float(g0)
        self.cap = int(cap)
        self.protos: list[torch.Tensor] = []  # 已长过连接的句子的慢核表征原型（归一化）

    def _norm(self, v: torch.Tensor) -> torch.Tensor:
        v = v.detach().reshape(-1)
        n = v.norm()
        return v / n if float(n) > 0 else v

    def novelty(self, v: torch.Tensor) -> float:
        """到最近连接原型的新奇度。没有原型返回 1.0（判新）。"""
        if not self.protos:
            return 1.0
        u = self._norm(v)
        best = 2.0
        for p in self.protos:
            best = min(best, 1.0 - float(torch.dot(u, p)))
        return best

    def n_nonzero(self) -> int:
        return int((self.b6.G != 0).sum().item())

    def maybe_grow(self, acc1: torch.Tensor) -> int:
        """按规则可能长新连接，返回本次新增的条数（0=没长）。"""
        v = self._norm(acc1)
        if self.novelty(v) <= self.tau:
            return 0  # 太像，挡掉，不长
        top = torch.topk(v, min(self.top_m, v.shape[-1])).indices.tolist()
        added = 0
        room = self.cap - self.n_nonzero()
        with torch.no_grad():
            for i in top:
                for j in top:
                    if i == j:
                        continue
                    if room <= 0:
                        break
                    if float(self.b6.G[i, j]) == 0.0:
                        self.b6.G[i, j] = self.g0
                        added += 1
                        room -= 1
                if room <= 0:
                    break
        self.protos.append(v)
        return added
