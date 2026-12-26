"""S5 权重跨进程留下。不是 27B，不翻 hasNeuralSubstrate。"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def weight_digest(net: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(net.state_dict().items(), key=lambda kv: kv[0]):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def save_body(
    path: Path,
    net: nn.Module,
    opt: torch.optim.Optimizer,
    step: int,
    meta: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "chendong-s5-body-v0",
            "step": int(step),
            "net": net.state_dict(),
            "opt": opt.state_dict(),
            "meta": meta or {},
            "weight_digest": weight_digest(net),
        },
        path,
    )


def load_body(
    path: Path,
    net: nn.Module,
    opt: torch.optim.Optimizer | None = None,
) -> tuple[int, dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return 0, {}
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(blob["net"])
    if opt is not None and blob.get("opt"):
        opt.load_state_dict(blob["opt"])
    return int(blob.get("step") or 0), dict(blob.get("meta") or {})
