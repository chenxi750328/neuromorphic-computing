#!/usr/bin/env python3
"""旧床 L0/L1 探针。不改完备稿，不翻基底，不覆盖 facts-body。"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

from _paths import OUTBOX
from chendong_exam_facts import _acc, _facts
from s5_encode import encode_text
from s5_substrate import SmallLifReadout

GAMMA = 0.8
ETA = 0.02
CLIP = 1.0
EPOCHS = 8
N_CLS = 20
# snntorch surrogate.atan 默认 alpha=2 的反传斜率，当作 σ(膜电位)。不是设计稿里的实测常数。
ATAN_ALPHA = 2.0


def _sigma(mem: torch.Tensor) -> torch.Tensor:
    z = (math.pi / 2.0) * ATAN_ALPHA * mem
    return (ATAN_ALPHA / 2.0) / (1.0 + z * z)


def _fresh(seed: int, device: torch.device) -> SmallLifReadout:
    torch.manual_seed(seed)
    return SmallLifReadout(n_cls=N_CLS).to(device)


def _train_l0(net: SmallLifReadout, rows: list[dict], device: torch.device) -> None:
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    net.train()
    for _ in range(EPOCHS):
        for rec in rows:
            x = encode_text(rec["teach"], 128, device)
            y = torch.tensor([int(rec["label"])], device=device)
            net.write(x)
            net.update(y, opt)


def _train_l1(net: SmallLifReadout, rows: list[dict], device: torch.device) -> None:
    """同拍更新。资格迹每个样本清零，8 拍内累积。不反传，不改偏置。"""
    net.train()
    for _ in range(EPOCHS):
        for rec in rows:
            x = encode_text(rec["teach"], 128, device)
            y = int(rec["label"])
            e1 = torch.zeros_like(net.fc1.weight)
            e2 = torch.zeros_like(net.fc2.weight)
            mem1 = net.lif1.init_leaky()
            mem2 = net.lif2.init_leaky()
            acc = torch.zeros(1, N_CLS, device=device)
            for _t in range(net.t):
                with torch.no_grad():
                    spk1, mem1 = net.lif1(net.fc1(x), mem1)
                    spk2, mem2 = net.lif2(net.fc2(spk1), mem2)
                    acc = acc + spk2
                    prob = torch.softmax(acc, dim=-1)
                    m = 1.0 - prob[0, y]
                    e1 = GAMMA * e1 + torch.outer(_sigma(mem1).squeeze(0), x.squeeze(0))
                    e2 = GAMMA * e2 + torch.outer(_sigma(mem2).squeeze(0), spk1.squeeze(0))
                    net.fc1.weight.add_(ETA * m * e1)
                    net.fc2.weight.add_(ETA * m * e2)
                    net.fc1.weight.clamp_(-CLIP, CLIP)
                    net.fc2.weight.clamp_(-CLIP, CLIP)


def _arm(kind: str, seed: int, first: list[dict], second: list[dict], device: torch.device) -> dict:
    net = _fresh(seed, device)
    train = _train_l0 if kind == "L0" else _train_l1
    train(net, first, device)
    exam_first = _acc(net, first, "exam", device)
    train(net, second, device)
    return {
        "exam_first": exam_first,
        "exam_second": _acc(net, second, "exam", device),
        "retest_first": _acc(net, first, "exam", device),
    }


def main() -> int:
    device = torch.device("cpu")
    rows = _facts()
    first, second = rows[:10], rows[10:]
    seeds = [0, 1, 2]
    arms = {
        "L0": [_arm("L0", s, first, second, device) for s in seeds],
        "L1": [_arm("L1", s, first, second, device) for s in seeds],
    }
    payload = {
        "schema": "chendong-l0-l1-probe-v0",
        "ok": True,
        "has_neural_substrate": False,
        "decides_complete_architecture": False,
        "net": "SmallLifReadout hash128 Linear+LIF+Linear+LIF T=8 n_cls=20",
        "boundary": "结果不自动决定完备稿慢核学习路，不改 B2a/B10/Wp。",
        "l0": "CE + Adam 3e-3, 8 epochs, backprop, includes bias",
        "l1": {
            "rule": "e = 0.8*e + outer(sigma(mem), pre); W += 0.02*m*e; clip[-1,1]",
            "sigma": "atan surrogate slope, alpha=2, not a design-doc measured constant",
            "m": "1 - softmax(spike_count_so_far)[y], same tick, no future",
            "eligibility": "reset each sample, accumulate inside T=8",
            "bias": "not updated",
            "adam_ewc": "absent; whole-scheme contrast, not a single-factor ablation",
        },
        "seeds": seeds,
        "arms": arms,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "l0-l1-probe-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
