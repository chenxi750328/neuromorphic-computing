"""N0 字表读出层：EmbedLifReadout。代替哈希桶接脉冲，取代 fc1。

层图（真源 docs/ops/N0架构与训练_高级模型设计_V0.md 一）：
文本 → 切单字 → 查字表 emb(512x64, 第0行<unk>零向量不训练)
  → idf 加权求和 → L2 归一化 → lif1(beta 0.9, T步, 无权重)
  → 脉冲计数 s1 → fc2(64→n_cls, 可训) → lif2(beta 0.9, T步) → 脉冲计数=类分数

不改 s5_substrate.py / s5_encode.py。这是新增独立模块。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F

from s5_vocab import Vocab


def _zero_row0_grad(grad: torch.Tensor) -> torch.Tensor:
    """第 0 行 <unk> 永久零向量：反传后清零该行梯度，不参与 optimizer.step()。"""
    grad = grad.clone()
    grad[0].zero_()
    return grad


class EmbedLifReadout(nn.Module):
    def __init__(
        self,
        vocab: Vocab,
        d_h: int = 64,
        n_cls: int = 20,
        t: int = 8,
        beta: float = 0.9,
    ):
        super().__init__()
        import snntorch as snn

        self.vocab = vocab
        self.d_h = d_h
        self.n_cls = n_cls
        self.t = t

        self.emb = nn.Embedding(vocab.size, d_h)
        with torch.no_grad():
            self.emb.weight[0].zero_()
            if vocab.size > 1:
                nn.init.normal_(self.emb.weight[1:], std=0.02)
        self.emb.weight.register_hook(_zero_row0_grad)

        idf = torch.zeros(vocab.size)
        for ch, i in vocab.char_to_id.items():
            idf[i] = vocab.idf(ch)
        self.register_buffer("idf_by_id", idf)

        self.fc2 = nn.Linear(d_h, n_cls)
        self.lif1 = snn.Leaky(beta=beta)
        self.lif2 = snn.Leaky(beta=beta)

    def _encode(self, text: str, device: torch.device) -> torch.Tensor:
        chars = list(text or "") or ["\0"]
        ids = [self.vocab.id_of(ch) for ch in chars]
        ids_t = torch.tensor(ids, dtype=torch.long, device=device)
        vecs = self.emb(ids_t)  # (L, d_h)
        w = self.idf_by_id.to(device)[ids_t].unsqueeze(-1)  # (L, 1)
        pooled = (vecs * w).sum(dim=0, keepdim=True)  # (1, d_h)
        n = pooled.norm()
        if float(n) > 0:
            pooled = pooled / n
        return pooled

    def write(self, text: str, device: torch.device | None = None) -> torch.Tensor:
        device = device or self.emb.weight.device
        x = self._encode(text, device)
        self._x = x
        return x

    def features(self) -> torch.Tensor:
        mem1 = self.lif1.init_leaky()
        hid = 0
        for _ in range(self.t):
            spk1, mem1 = self.lif1(self._x, mem1)
            hid = hid + spk1
        return hid

    def read(self) -> torch.Tensor:
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        acc = 0
        for _ in range(self.t):
            spk1, mem1 = self.lif1(self._x, mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            acc = acc + spk2
        return acc

    def update(self, y: torch.Tensor, opt: torch.optim.Optimizer) -> float:
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.read(), y)
        loss.backward()
        opt.step()
        return float(loss.detach())

    def freeze_fc2_rows(self, rows: range) -> None:
        """冻旧类输出行：反传后清零这些行的梯度。"""
        mask = torch.ones(self.n_cls, dtype=torch.bool)
        mask[list(rows)] = False  # False = 该行冻结

        def _hook_w(grad: torch.Tensor) -> torch.Tensor:
            g = grad.clone()
            g[~mask] = 0.0
            return g

        def _hook_b(grad: torch.Tensor) -> torch.Tensor:
            g = grad.clone()
            g[~mask] = 0.0
            return g

        self.fc2.weight.register_hook(_hook_w)
        self.fc2.bias.register_hook(_hook_b)
