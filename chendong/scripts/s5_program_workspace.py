"""可编程工作区（设计稿第 16 条）。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 16 条（2026-10-04 补写）。

**和黑板 B9 不是同一块**：B9 是「竞争写 + 衰减释放 + 当拍广播」的临时板上记忆
（32 槽 × 256 维，同时亮 ≤ 8，自动进位、自动 ×0.9、低于 0.05 释放）。本工作区是
**显式寻址 + 持久 + 不衰减**的一块寄存器堆 M ∈ R^{N×64}（本轮 N=4），初值全 0，
**只有被显式写才变**——不竞争、不释放、不衰减。

两个接口：

- **写** `write(addr, vec64)`：覆盖写 `M[addr] ← vec64`。
- **读** `read(addr)` → 单个 64 维；`read_all()` → `[N*64]`；`read_mean()` → 64 维均值。

**谁写**：8 拍里指定的两拍（`ws_write_ticks=(0,3)`），各写当拍黑板广播 `r64_t`，
地址 = `t mod N`。这是一组**预设写点（程序）**。
**谁读**：**外层每个新步开头**读 `read_mean()`，以固定系数 α 并进前提 `q_k` 后再进本步 8 拍。
"""
from __future__ import annotations

import torch


class ProgrammableWorkspace:
    def __init__(self, n_reg: int = 4, d: int = 64) -> None:
        self.n_reg = int(n_reg)
        self.d = int(d)
        self.reg = torch.zeros(self.n_reg, self.d)
        self.n_writes = 0
        self.n_reads = 0

    def write(self, addr: int, vec: torch.Tensor) -> None:
        """覆盖写：把 vec 写进第 addr 个寄存器（按 n_reg 取模）。"""
        a = int(addr) % self.n_reg
        v = vec.detach().reshape(-1)[: self.d].clone()
        if v.numel() < self.d:
            pad = torch.zeros(self.d)
            pad[: v.numel()] = v
            v = pad
        self.reg[a] = v
        self.n_writes += 1

    def read(self, addr: int) -> torch.Tensor:
        self.n_reads += 1
        return self.reg[int(addr) % self.n_reg].clone()

    def read_all(self) -> torch.Tensor:
        self.n_reads += 1
        return self.reg.reshape(-1).clone()

    def read_mean(self) -> torch.Tensor:
        self.n_reads += 1
        if self.n_writes == 0:
            return torch.zeros(self.d)
        return self.reg.mean(dim=0)

    def reset(self) -> None:
        self.reg.zero_()
        self.n_writes = 0
        self.n_reads = 0
