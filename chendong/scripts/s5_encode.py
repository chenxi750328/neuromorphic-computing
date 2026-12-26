"""原文进网 vs 旧哈希通道。哈希只留给对照烟，不得当默认标签。"""
from __future__ import annotations

import hashlib

import torch


def _ngram_bucket(s: str, d: int) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:4], "big") % d


def encode_text(text: str, d: int = 128, device: torch.device | None = None) -> torch.Tensor:
    """原文字/二字/三字打进 d 维。是原文特征，不是整句 SHA256 当标签。"""
    chars = list(text or "") or ["\0"]
    vec = torch.zeros(d, dtype=torch.float32)
    for ch in chars:
        vec[_ngram_bucket("1:" + ch, d)] += 1.0
    for i in range(len(chars) - 1):
        vec[_ngram_bucket("2:" + chars[i] + chars[i + 1], d)] += 1.5
    for i in range(len(chars) - 2):
        vec[_ngram_bucket("3:" + chars[i] + chars[i + 1] + chars[i + 2], d)] += 2.0
    n = vec.norm()
    if float(n) > 0:
        vec = vec / n
    if device is not None:
        vec = vec.to(device)
    return vec.unsqueeze(0)


def encode_hash(text: str, d: int = 128, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """旧烟：SHA256 → 向量，标签 = hash%10。只作对照，证明和原文通道不是同一条。"""
    raw = hashlib.sha256((text or "").encode()).digest()
    reps = (d + len(raw) - 1) // len(raw)
    buf = (raw * reps)[:d]
    x = torch.tensor([b / 127.5 - 1.0 for b in buf], dtype=torch.float32)
    y = torch.tensor([int.from_bytes(raw[:2], "big") % 10], dtype=torch.long)
    if device is not None:
        x = x.to(device)
        y = y.to(device)
    return x.unsqueeze(0), y
