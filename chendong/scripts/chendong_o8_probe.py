#!/usr/bin/env python3
"""O8 在线反向探针（旧床版，档A）：和 C1 只差「什么时候反向」。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §10.5。
本项目自提，业界文件没写这条，不引文献。不预设它能防遗忘，跑了才知道。

O8：每一拍反向一次并更新，截断长度1（拍间 detach，不展开跨拍图）。
C1：并排基线，8拍走完后反向一次（同一组参数、同一损失、同一优化器）。

不改 s5_encode.py / s5_substrate.py / s5_slow_fast.py / chendong_pack_jia.py。
不翻 hasNeuralSubstrate。不预设结论，回考掉了就照实写掉了。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

from _paths import OUTBOX
from chendong_exam_facts import _acc, _facts, _train
from s5_encode import encode_text
from s5_substrate import SmallLifReadout

EPOCHS = 8
N_CLS = 20
LR = 3e-3
TRUNCATION_LENGTH = 1  # 可调项，1 起步，见 §10.5


def _fresh(seed: int, device: torch.device) -> tuple[SmallLifReadout, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    net = SmallLifReadout(n_cls=N_CLS).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    return net, opt


def _train_o8(
    net: SmallLifReadout, opt: torch.optim.Optimizer, rows: list[dict], device: torch.device
) -> int:
    """每一拍反向一次，截断长度=TRUNCATION_LENGTH（拍间 detach mem1/mem2/acc）。
    返回本次调用总共执行的 backward 次数（每条样本每拍各一次）。
    """
    net.train()
    n_updates = 0
    for _ in range(EPOCHS):
        for rec in rows:
            x = encode_text(rec["teach"], 128, device)
            y = torch.tensor([int(rec["label"])], device=device)
            mem1 = net.lif1.init_leaky()
            mem2 = net.lif2.init_leaky()
            acc = torch.zeros(1, N_CLS, device=device)
            for _t in range(net.t):
                s1, mem1 = net.lif1(net.fc1(x), mem1)
                s2, mem2 = net.lif2(net.fc2(s1), mem2)
                acc = acc + s2
                loss_t = F.cross_entropy(acc, y)
                opt.zero_grad(set_to_none=True)
                loss_t.backward()
                opt.step()
                n_updates += 1
                # 截断长度 1：进下一拍前把跨拍状态 detach，不展开图
                mem1 = mem1.detach()
                mem2 = mem2.detach()
                acc = acc.detach()
    return n_updates


def _arm_c1(seed: int, first: list[dict], second: list[dict], device: torch.device) -> dict:
    net, opt = _fresh(seed, device)
    _train(net, opt, first, "teach", device, EPOCHS)
    exam_first = _acc(net, first, "exam", device)
    _train(net, opt, second, "teach", device, EPOCHS)
    return {
        "exam_first": exam_first,
        "exam_second": _acc(net, second, "exam", device),
        "retest_first": _acc(net, first, "exam", device),
    }


def _arm_o8(seed: int, first: list[dict], second: list[dict], device: torch.device) -> dict:
    net, opt = _fresh(seed, device)
    n1 = _train_o8(net, opt, first, device)
    exam_first = _acc(net, first, "exam", device)
    n2 = _train_o8(net, opt, second, device)
    return {
        "exam_first": exam_first,
        "exam_second": _acc(net, second, "exam", device),
        "retest_first": _acc(net, first, "exam", device),
        "backward_calls_stage1": n1,
        "backward_calls_stage2": n2,
    }


def main() -> int:
    device = torch.device("cpu")
    rows = _facts()
    first, second = rows[:10], rows[10:]
    seeds = [0, 1, 2]

    c1_by_seed = [_arm_c1(s, first, second, device) for s in seeds]
    o8_by_seed = [_arm_o8(s, first, second, device) for s in seeds]

    # 判定：O8 三数是否不低于 C1（同 seed 并排），回考不得低于基线（§10.5 要求）
    per_seed_compare = []
    for s, c1, o8 in zip(seeds, c1_by_seed, o8_by_seed):
        per_seed_compare.append(
            {
                "seed": s,
                "exam_first_o8_ge_c1": o8["exam_first"] >= c1["exam_first"],
                "exam_second_o8_ge_c1": o8["exam_second"] >= c1["exam_second"],
                "retest_first_o8_ge_c1": o8["retest_first"] >= c1["retest_first"],
            }
        )

    payload = {
        "schema": "chendong-o8-probe-v0",
        "ok": True,
        "has_neural_substrate": False,
        "decides_complete_architecture": False,
        "spec": "docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §10.5",
        "tier": "档A（旧床，SmallLifReadout+哈希输入）",
        "truncation_length": TRUNCATION_LENGTH,
        "encode": "hash-128-bucket（本探针不换字表，与 C1 同一输入）",
        "seeds": seeds,
        "arms": {
            "C1": c1_by_seed,
            "O8": o8_by_seed,
        },
        "per_seed_compare_o8_vs_c1": per_seed_compare,
        "note": (
            "本项目自提，业界文件没写这条，不引文献。不预设它能防遗忘。"
            "三数掉了就照实写掉了，不当『在线反向已解决遗忘』宣称。"
            "本探针跑在旧床（哈希输入）上，不覆盖完备稿的 B2a/B10/Wp（O8 完备稿版见档B，"
            "依赖完备架构主干先建出来，本轮未建）。"
        ),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "o8-probe-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
