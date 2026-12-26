"""陈东 S5 基底模块：只经 write / read / update。不是 27B，不是 266 LIF。"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F


class SmallReadout(nn.Module):
    def __init__(self, d_in: int = 128, d_h: int = 64, n_cls: int = 10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU(), nn.Linear(d_h, n_cls))

    def write(self, x: torch.Tensor) -> torch.Tensor:
        self._x = x
        return x

    def read(self) -> torch.Tensor:
        return self.net(self._x)

    def update(self, y: torch.Tensor, opt: torch.optim.Optimizer) -> float:
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.read(), y)
        loss.backward()
        opt.step()
        return float(loss.detach())


class SmallLifReadout(nn.Module):
    def __init__(self, d_in: int = 128, d_h: int = 64, n_cls: int = 10, t: int = 8, beta: float = 0.9):
        super().__init__()
        import snntorch as snn

        self.fc1 = nn.Linear(d_in, d_h)
        self.lif1 = snn.Leaky(beta=beta)
        self.fc2 = nn.Linear(d_h, n_cls)
        self.lif2 = snn.Leaky(beta=beta)
        self.t = t

    def write(self, x: torch.Tensor) -> torch.Tensor:
        self._x = x
        return x

    def features(self) -> torch.Tensor:
        mem1 = self.lif1.init_leaky()
        hid = 0
        for _ in range(self.t):
            spk1, mem1 = self.lif1(self.fc1(self._x), mem1)
            hid = hid + spk1
        return hid

    def read(self) -> torch.Tensor:
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        acc = 0
        for _ in range(self.t):
            spk1, mem1 = self.lif1(self.fc1(self._x), mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            acc = acc + spk2
        return acc

    def update(self, y: torch.Tensor, opt: torch.optim.Optimizer) -> float:
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.read(), y)
        loss.backward()
        opt.step()
        return float(loss.detach())
