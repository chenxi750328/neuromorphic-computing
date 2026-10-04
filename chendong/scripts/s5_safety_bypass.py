"""安全旁路（设计稿第 15 条）。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 15 条（2026-10-04 补写）：

- 规则写在哪：**答题时刻**的一道硬规则，不改 8 拍、不改权重、不新增可学块。B11 的 20 类分数
  先算出来，再看要不要改走这条规则。
- 读哪些量：读 **B10 累计 20 类分数 `acc10`** 的**置信度**（softmax 最大值）与 **B6 快层表征**
  （8 拍累计脉冲 64 维）。教学时网络自己按标签把「每个类别的 B6 表征原型」记下来（原型=该类
  教句 B6 表征的滑动平均，是网络自己的记忆，不是外挂表）。**考试不被污染。**
- 规则：置信度 `< conf_threshold`（本条新加阈值）时**改走规则**——取 B6 表征**最近的类别原型**
  作为答案；否则仍取 20 类 argmax。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class SafetyBypass:
    def __init__(self, conf_threshold: float = 0.5) -> None:
        self.conf_threshold = float(conf_threshold)
        self.protos: dict[int, torch.Tensor] = {}
        self.counts: dict[int, int] = {}
        self.n_bypass = 0
        self.n_total = 0

    @staticmethod
    def _conf(logits: torch.Tensor) -> float:
        p = torch.softmax(logits.detach().reshape(-1), dim=-1)
        return float(p.max().item())

    def observe(self, label: int, b6_vec: torch.Tensor) -> None:
        """教学时按标签记下 B6 表征原型（滑动平均）。"""
        v = b6_vec.detach().reshape(-1).clone()
        if label in self.protos:
            n = self.counts[label]
            self.protos[label] = (self.protos[label] * n + v) / (n + 1)
            self.counts[label] = n + 1
        else:
            self.protos[label] = v
            self.counts[label] = 1

    def decide(self, logits: torch.Tensor, b6_vec: torch.Tensor) -> tuple[int, bool]:
        """返回 (答案类别, 是否走了旁路)。"""
        self.n_total += 1
        argmax = int(logits.detach().reshape(-1).argmax().item())
        if self._conf(logits) >= self.conf_threshold or not self.protos:
            return argmax, False
        v = b6_vec.detach().reshape(-1)
        best_l, best_s = argmax, -2.0
        for l, p in self.protos.items():
            s = float(F.cosine_similarity(v.unsqueeze(0), p.unsqueeze(0)).item())
            if s > best_s:
                best_s, best_l = s, int(l)
        self.n_bypass += 1
        return best_l, True
