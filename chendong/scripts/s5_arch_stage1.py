"""完备架构 §九第3步 · 主干第一段：B1a → B2a → B3 → B4 → B5。

不是 §一/N0训练稿 的 EmbedLifReadout（那份用简化重复注入，本模块用 B4 latency）。
两者都保留，互不覆盖，供后续对照。本模块只做到慢核，返回 8 拍脉冲计数。快层、黑板和外层循环在别的文件里，不在这里。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §3.3、§3.4、§七、§九第3步。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from s5_b4_latency import latency_encode, slow_core_forward
from s5_vocab import Vocab


class ArchStage1(nn.Module):
    """B1a 文本前端 + B2a 字突触表 + B3 IF-1 + B4 latency + B5 慢核。

    输出：慢核 8 拍脉冲计数 [B, 64]，不是类别分数。类别分数在读出里算。
    """

    def __init__(
        self,
        vocab: Vocab,
        d_h: int = 64,
        t_steps: int = 8,
        beta: float = 0.9,
        g: float = 1.0,
        front: str = "char",
        idf_pow: float = 1.0,
    ):
        super().__init__()
        from s5_b4_latency import make_b5_lif

        self.vocab = vocab
        self.d_h = d_h
        self.t_steps = t_steps
        self.g = g
        self.front = front
        self.idf_pow = float(idf_pow)

        if front == "hash":
            # 同一张网的对照：只换 B2a。128 维哈希特征接 128→64 突触，后面的块不动。
            self.hash_fc = nn.Linear(128, d_h)
            self.syn = None
        elif front not in ("char", "charmix"):
            raise ValueError(front)
        else:
            # char：可学字嵌入 + idf 池化。charmix：再加一路可学的 n-gram 哈希投影（保字序）。
            self.hash_fc = nn.Linear(128, d_h) if front == "charmix" else None
            # B2a：行数等于字表。上限 512，这 20 句是 108，不预填空行。
            self.syn = nn.Embedding(vocab.size, d_h)
            with torch.no_grad():
                self.syn.weight[0].zero_()
                if vocab.size > 1:
                    nn.init.normal_(self.syn.weight[1:], std=0.02)
            self.syn.weight.register_hook(self._zero_row0_grad)
            # 静默突触（第 13 条）：一组字突触行初为「静默」——前向照常，梯度被清 0
            # （权重不动），等这些行被唤醒后才放进梯度。默认空集=逐个字表行都正常学。
            self._silent_rows: set[int] = set()
            self._silent_hook = self.syn.weight.register_hook(self._zero_silent_grad)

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

    def _zero_silent_grad(self, grad: torch.Tensor) -> torch.Tensor:
        """静默行梯度清 0：这些字表行暂时不学（前向照常贡献，只是不进更新）。"""
        if not self._silent_rows:
            return grad
        g = grad.clone()
        for r in self._silent_rows:
            g[r].zero_()
        return g

    def set_silent_rows(self, rows) -> None:
        """把一组字表行设为静默（梯度门关闭）。"""
        self._silent_rows = set(int(r) for r in rows)

    def wake_rows(self, rows) -> None:
        """唤醒：从静默集合里移除这些行，之后正常接收梯度。"""
        self._silent_rows -= set(int(r) for r in rows)

    @property
    def n_silent(self) -> int:
        return len(self._silent_rows)

    def _b1a_b2a_b3(self, text: str, device: torch.device) -> torch.Tensor:
        """B1a + B2a + B3。char 走字突触；hash 用固定 n-gram；charmix=字突触+可学 n-gram 投影。"""
        if self.front == "hash":
            from s5_encode import encode_text

            x = encode_text(text, 128, device)
            pooled = self.hash_fc(x)
        else:
            chars = list(text or "") or ["\0"]
            ids = torch.tensor([self.vocab.id_of(c) for c in chars], dtype=torch.long, device=device)
            vecs = self.syn(ids)  # [L, 64]
            w = (self.idf_by_id.to(device)[ids] ** self.idf_pow).unsqueeze(-1)  # [L, 1]
            pooled = (vecs * w).sum(dim=0, keepdim=True)  # [1, 64] —— B2a 突触后电流在慢核上自然累加
            if self.front == "charmix":
                from s5_encode import encode_text

                pooled = pooled + self.hash_fc(encode_text(text, 128, device))  # 再叠一路可学 n-gram
        n = pooled.norm()
        if float(n) > 0:
            pooled = pooled / n
        return pooled  # B3 输出，已 L2 归一化

    def forward_from_text(self, text: str, device: torch.device | None = None) -> torch.Tensor:
        device = device or next(self.parameters()).device
        v = self._b1a_b2a_b3(text, device)  # [1, 64]
        spikes = latency_encode(v, self.t_steps, self.g)  # B4: [T, 1, 64]
        acc = slow_core_forward(spikes, self.lif5, self.t_steps)  # B5
        return acc  # [1, 64] 慢核脉冲计数

    def forward_from_current(self, v: torch.Tensor) -> torch.Tensor:
        """跳过 B1a/B2a，直接从已算好的 B3 电流 v 起跑 B4→B5。用于 T-INFO 自检对照。"""
        spikes = latency_encode(v, self.t_steps, self.g)
        return slow_core_forward(spikes, self.lif5, self.t_steps)
