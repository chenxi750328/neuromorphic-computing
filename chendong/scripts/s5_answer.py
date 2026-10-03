"""答案是一串字，不是 20 类序号。

字表按考卷答案的出现顺序收集，最后是停字。停下来那一步的每一拍，把黑板广播
（64 维）和这一拍的拍号（8 维独热）拼起来，答案突触用这一拍的电流选一个字。
前几拍对齐答案本身，后面的拍对齐停字。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

STOP = "停"
T_STEPS = 8
# 2026-10-02 广播对照：同一事实余弦已经到 0.90，首字仍翻到停字下面，两边空隙大约是 1。
STOP_MARGIN = 1.0


def answer_tick_loss(
    logits: torch.Tensor, target: int, stop_id: int, margin: float = STOP_MARGIN,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """交叉熵。写正文的那一拍，正确字还要比停字高出 margin，不够的部分加进来。

    写停字的那一拍不加这一项。2026-10-03 试过反过来也要求停字高出正文字 1，
    换问法仍 4/20、教句从 11 落到 10，「4」照样写成「44」，所以不加。
    weight：按字频给的类别权重（见 symbol_weights），压高频字。
    单样本一个拍，默认 mean 会把权重除掉（等于没加），所以带权重时改成不归一。
    """
    target_t = torch.tensor([target], device=logits.device)
    if weight is None:
        ce = F.cross_entropy(logits, target_t)
    else:
        ce = F.cross_entropy(logits, target_t, weight=weight, reduction="none").sum()
    if target == stop_id:
        return ce
    gap = logits[0, target] - logits[0, stop_id]
    return ce + torch.relu(margin - gap)


def answer_symbols(rows: list[dict]) -> list[str]:
    seen: list[str] = []
    ordered = sorted(rows, key=lambda rec: int(rec["label"]))
    for rec in ordered:
        for ch in str(rec["answer"]):
            if ch not in seen:
                seen.append(ch)
    if STOP in seen:
        raise ValueError("答案里不能含停字")
    seen.append(STOP)
    return seen


def symbol_weights(symbols: list[str], rows: list[dict], smooth: float = 0.5) -> torch.Tensor:
    """按字在答案里出现的次数给权重，压高频字（3、0、1）。

    2026-10-03 首字探针：突触在第 0 拍偏高频字，北京广播离自己教句 0.87 首字仍出「3」。
    权重取「平均次数的 smooth 次方 / 本字次数的 smooth 次方」，均值归一到 1，损失尺度不变。
    停字不按出现次数算，取正文字权重的最大值，免得停字被压下去。
    """
    stop = len(symbols) - 1
    counts = torch.zeros(len(symbols))
    for rec in rows:
        for ch in str(rec["answer"]):
            counts[symbols.index(ch)] += 1.0
    body = counts[:stop]
    body_mean = float(body[body > 0].mean()) if float(body.sum()) > 0 else 1.0
    w = (body_mean / body.clamp(min=1.0)) ** smooth
    w[body <= 0] = 1.0
    w = w / w.mean()
    return torch.cat([w, w.max().reshape(1)])



def encode_answer(text: str, symbols: list[str], t_steps: int = T_STEPS) -> list[int]:
    stop = len(symbols) - 1
    if symbols[stop] != STOP:
        raise ValueError("字表最后一字必须是停字")
    ids = [symbols.index(ch) for ch in text]
    ids.append(stop)
    if len(ids) > t_steps:
        raise ValueError(f"答案 {text!r} 加上停字超过 {t_steps} 拍")
    ids.extend([stop] * (t_steps - len(ids)))
    return ids


def decode_answer(ids: list[int], symbols: list[str]) -> str:
    stop = len(symbols) - 1
    chars: list[str] = []
    for idx in ids:
        if idx == stop:
            break
        chars.append(symbols[idx])
    return "".join(chars)


class AnswerReadout(nn.Module):
    """答案突触：每一拍输入是广播拼拍号，电流的 argmax 就是这一拍写出的字。

    extra_dim>0 时，每一拍还多读一份「原句的前端电流」（64 维）。前端电流里事实最全
    （同事实 0.702 / 跨事实 0.059、最近邻命中 18/20），黑板广播混合后跨事实被抬到 0.512。
    答案突触除读广播，再读一眼原句，就是给它一个不经过黑板混合的事实入口。
    """

    def __init__(
        self, symbols: list[str], t_steps: int = T_STEPS, beta: float = 0.9, extra_dim: int = 0
    ) -> None:
        super().__init__()
        import snntorch as snn

        self.symbols = list(symbols)
        self.t_steps = t_steps
        self.extra_dim = int(extra_dim)
        # 按字频的类别权重，压高频字。训练时由调用方设（symbol_weights），考试用不到。
        self.class_weight: torch.Tensor | None = None
        # 输入 = 广播 64 + 拍号 t_steps + 上一拍写的字（字表维独热，第一拍前全零）+ 可选原句 64
        self.fc = nn.Linear(64 + t_steps + len(symbols) + self.extra_dim, len(symbols))
        self.lif = snn.Leaky(beta=beta)

    def init_state(self) -> torch.Tensor:
        return self.lif.init_leaky()

    def scores(self, r64: torch.Tensor, t: int, prev=None, extra=None) -> torch.Tensor:
        if r64.dim() == 1:
            r64 = r64.unsqueeze(0)
        pos = r64.new_zeros(r64.shape[0], self.t_steps)
        pos[:, t] = 1.0
        if prev is None:
            prev = r64.new_zeros(r64.shape[0], len(self.symbols))
        parts = [r64, pos, prev]
        if self.extra_dim:
            if extra is None:
                extra = r64.new_zeros(r64.shape[0], self.extra_dim)
            elif extra.dim() == 1:
                extra = extra.unsqueeze(0)
            parts.append(extra)
        return self.fc(torch.cat(parts, dim=-1))
