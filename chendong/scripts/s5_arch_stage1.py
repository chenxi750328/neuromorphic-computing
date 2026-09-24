"""完备架构 §九第3步 · 主干第一段：B1a → B2a → B3 → B4 → B5。

不是 §一/N0训练稿 的 EmbedLifReadout（那份用简化重复注入，本模块用 B4 latency）。
两者都保留，互不覆盖，供后续对照。B6 及以后未接，本模块只返回慢核 8 拍脉冲计数。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §3.3、§3.4、§七、§九第3步。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from s5_b4_latency import latency_encode, slow_core_forward
from s5_vocab import Vocab


class ArchStage1(nn.Module):
    """B1a 文本前端 + B2a 字突触表 + B3 IF-1 + B4 latency + B5 慢核。

    输出：慢核 8 拍脉冲计数 [B, 64]（不是类分数，B6 以后未接）。
    """

    def __init__(self, vocab: Vocab, d_h: int = 64, t_steps: int = 8, beta: float = 0.9, g: float = 1.0):
        super().__init__()
        from s5_b4_latency import make_b5_lif

        self.vocab = vocab
        self.d_h = d_h
        self.t_steps = t_steps
        self.g = g

        # B2a：感觉神经元(512) -> 慢核(64) 的突触矩阵，与 s5_embed_readout 同规格但独立参数
        self.syn = nn.Embedding(vocab.size, d_h)
        with torch.no_grad():
            self.syn.weight[0].zero_()
            if vocab.size > 1:
                nn.init.normal_(self.syn.weight[1:], std=0.02)
        self.syn.weight.register_hook(self._zero_row0_grad)

        idf = torch.zeros(vocab.size)
        for ch, i in vocab.char_to_id.items():
            idf[i] = vocab.idf(ch)
        self.register_buffer("idf_by_id", idf)

        self.lif5 = make_b5_lif(beta)

    @staticmethod
    def _zero_row0_grad(grad: torch.Tensor) -> torch.Tensor:
        g = grad.clone()
        g[0].zero_()
        return g

    def _b1a_b2a_b3(self, text: str, device: torch.device) -> torch.Tensor:
        """B1a 切字 + B2a 突触矩阵累加电流 + B3 L2 归一化，得 IF-1 上的实值电流 v ∈ R^64。"""
        chars = list(text or "") or ["\0"]
        ids = torch.tensor([self.vocab.id_of(c) for c in chars], dtype=torch.long, device=device)
        vecs = self.syn(ids)  # [L, 64]
        w = self.idf_by_id.to(device)[ids].unsqueeze(-1)  # [L, 1]
        pooled = (vecs * w).sum(dim=0, keepdim=True)  # [1, 64] —— B2a 突触后电流在慢核上自然累加
        n = pooled.norm()
        if float(n) > 0:
            pooled = pooled / n
        return pooled  # B3 输出，已 L2 归一化

    def forward_from_text(self, text: str, device: torch.device | None = None) -> torch.Tensor:
        device = device or self.syn.weight.device
        v = self._b1a_b2a_b3(text, device)  # [1, 64]
        spikes = latency_encode(v, self.t_steps, self.g)  # B4: [T, 1, 64]
        acc = slow_core_forward(spikes, self.lif5, self.t_steps)  # B5
        return acc  # [1, 64] 慢核脉冲计数

    def forward_from_current(self, v: torch.Tensor) -> torch.Tensor:
        """跳过 B1a/B2a，直接从已算好的 B3 电流 v 起跑 B4→B5。用于 T-INFO 自检对照。"""
        spikes = latency_encode(v, self.t_steps, self.g)
        return slow_core_forward(spikes, self.lif5, self.t_steps)
