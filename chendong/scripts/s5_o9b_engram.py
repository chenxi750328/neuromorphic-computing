"""O9 乙 · 网自己把新旧突触分开，不共享同一次梯度。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 9 条（O9 乙，2026-10-04 补写）：

- 新突触长在哪：每一「组」一条自己的联想读出突触 W_g（64→20），组间不相交。共享的只有前端编码。
- 「这句是新的」用哪个已有信号：用 B8「太像就挡」那一路新奇度，阈值沿用 τ=0.15，不改。
  组 g 的原型 proto_g = 该组成员当前 v 的均值再 L2 归一。样本新奇度 nov_g = 1 − cos(v, proto_g)。
  还没有组，或 min_g nov_g > τ → 开新组；否则归 argmin_g nov_g 的旧组。
- 训练：只对样本所属组的 W_g 与共享前端做一次交叉熵 + Adam；其余组的 W 不动。
- 召回：考句 v → 取原型最近的组 g* → 用 W_g* 算 20 类。不挤进同一张读出。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

B8_TAU = 0.15  # 沿用 B8「太像就挡」的新奇门，不改


class EngramGroups:
    """分组联想突触 + 网络自定分组。encode(text)->[64] 由调用方给（共享前端）。"""

    def __init__(self, encode, n_cls: int = 20, tau: float = B8_TAU, lr: float = 3e-3) -> None:
        self.encode = encode
        self.n_cls = n_cls
        self.tau = float(tau)
        self.lr = float(lr)
        self.members: list[list[str]] = []          # 每组的事实文本（teach 句）
        self.heads: list[nn.Linear] = []
        self.opts: list[torch.optim.Optimizer] = []

    def _proto(self, g: int) -> torch.Tensor:
        vs = torch.stack([self.encode(t) for t in self.members[g]])
        p = vs.mean(dim=0)
        n = p.norm()
        return p / n if float(n) > 0 else p

    def novelty(self, v: torch.Tensor) -> tuple[int, float]:
        """返回 (最近的组号, 到它的新奇度)。没有组时返回 (-1, 1.0)。"""
        if not self.members:
            return -1, 1.0
        best_g, best_nov = -1, 2.0
        for g in range(len(self.members)):
            nov = 1.0 - float(F.cosine_similarity(v.unsqueeze(0), self._proto(g).unsqueeze(0)).item())
            if nov < best_nov:
                best_nov, best_g = nov, g
        return best_g, best_nov

    def assign(self, text: str, v: torch.Tensor) -> int:
        """按网络自己的新奇度决定归组；过线或没有组就新长一组。"""
        g, nov = self.novelty(v)
        if g < 0 or nov > self.tau:
            self.members.append([text])
            head = nn.Linear(v.shape[0], self.n_cls)
            self.heads.append(head)
            self.opts.append(torch.optim.Adam(head.parameters(), lr=self.lr))
            return len(self.members) - 1
        # 更新会漏掉原型：原型按成员当前编码现算，不另存。
        self.members[g].append(text)
        return g

    def recall_group(self, v: torch.Tensor) -> int:
        g, _ = self.novelty(v)
        if g < 0:
            raise RuntimeError("没有已占组")
        return g

    def recall_logits(self, v: torch.Tensor) -> torch.Tensor:
        g = self.recall_group(v)
        return self.heads[g](v.unsqueeze(0)).squeeze(0)

    def train_one(self, text: str, v: torch.Tensor, label: int, enc_opt: torch.optim.Optimizer) -> int:
        g = self.assign(text, v)
        logits = self.heads[g](v.unsqueeze(0))
        loss = F.cross_entropy(logits, torch.tensor([label]))
        enc_opt.zero_grad(set_to_none=True)
        self.opts[g].zero_grad(set_to_none=True)
        loss.backward()
        enc_opt.step()
        self.opts[g].step()
        return g
