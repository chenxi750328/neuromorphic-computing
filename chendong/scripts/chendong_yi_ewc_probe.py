#!/usr/bin/env python3
"""包乙 EWC 探针：小 ANN + 固定 n-gram 不变，只把「学后 10」换成防遗忘变体。

对照是官方乙（顺序学后 10、回考 0）。候选：
- baseline：顺序学（逐样本，复现官方口径）
- ewc：加对角 Fisher 罚项
- freeze_old_rows：冻住读出头旧类 0–9 的输出行，只改新行
- freeze_old_rows_ewc：旧行冻结 + EWC

不动官方乙记录，只多报一条推进面。不翻基底。
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from _paths import OUTBOX
from chendong_exam_facts import _acc, _facts
from s5_encode import encode_text
from s5_slow_fast import ann_to_lif
from s5_substrate import SmallReadout

OUT = OUTBOX / "yi-ewc-probe-latest.json"


def _train(
    net,
    opt,
    rows,
    field,
    device,
    epochs: int,
    fisher=None,
    theta=None,
    lam: float = 0.0,
) -> None:
    """逐样本顺序学；给了 fisher/theta 就加 EWC 罚项。与官方乙同口径。"""
    net.train()
    for _ in range(epochs):
        for rec in rows:
            x = encode_text(rec[field], 128, device)
            y = torch.tensor([int(rec["label"])], device=device)
            net.write(x)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net.read(), y)
            if fisher:
                pen = 0.0
                for n, p in net.named_parameters():
                    if n in fisher:
                        pen = pen + (fisher[n] * (p - theta[n]) ** 2).sum()
                loss = loss + lam * pen
            loss.backward()
            opt.step()


def _fisher(net, rows, field, device) -> tuple[dict, dict]:
    """逐样本 Fisher（对角）。theta_star = 学完前 10 的权重快照。"""
    net.train()
    fisher = {n: torch.zeros_like(p) for n, p in net.named_parameters()}
    for rec in rows:
        x = encode_text(rec[field], 128, device)
        y = torch.tensor([int(rec["label"])], device=device)
        net.zero_grad(set_to_none=True)
        net.write(x)
        F.cross_entropy(net.read(), y).backward()
        for n, p in net.named_parameters():
            if p.grad is not None:
                fisher[n] = fisher[n] + p.grad.detach() ** 2
    for n in fisher:
        fisher[n] = fisher[n] / max(len(rows), 1)
    theta = {n: p.detach().clone() for n, p in net.named_parameters()}
    return fisher, theta


def _freeze_old_rows(fc2, k: int = 10):
    """冻住读出头旧类 0–(k-1) 的输出行：梯度置零 + 每步后回写原值。返回还原函数。"""
    old_w = fc2.weight.data[:k].clone()
    old_b = fc2.bias.data[:k].clone()
    idx = torch.arange(k)

    def _restore(_m=None):
        with torch.no_grad():
            fc2.weight.data[:k] = old_w
            fc2.bias.data[:k] = old_b

    fc2.weight.register_hook(lambda g: g.index_fill(0, idx, 0.0))
    fc2.bias.register_hook(lambda g: g.index_fill(0, idx, 0.0))
    _restore()
    return _restore


def _run(seed: int, lam: float, epochs: int, mode: str) -> dict:
    device = torch.device("cpu")
    rows = _facts()
    first, second = rows[:10], rows[10:]
    torch.manual_seed(seed)
    net = SmallReadout(n_cls=20).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)

    _train(net, opt, first, "teach", device, epochs)
    exam_first = _acc(net, first, "exam", device)
    fisher, theta = _fisher(net, first, "teach", device)

    use_ewc = "ewc" in mode
    freeze_rows = "freeze_old_rows" in mode
    _restore = None
    if freeze_rows:
        # 冻住旧类 0–9 的输出行（读出头旧标签）；新行 10–19 与 fc1 继续学。
        _restore = _freeze_old_rows(net.net[2], k=10)

    _train(net, opt, second, "teach", device, epochs, fisher if use_ewc else None, theta, lam if use_ewc else 0.0)
    if _restore is not None:
        _restore()

    ann = {
        "exam_first": exam_first,
        "exam_second": _acc(net, second, "exam", device),
        "retest_first": _acc(net, first, "exam", device),
    }

    lif = ann_to_lif(net).to(device)
    conv = {
        "exam_first": _acc(lif, first, "exam", device),
        "exam_second": _acc(lif, second, "exam", device),
        "retest_first": _acc(lif, first, "exam", device),
        "drop_retest_vs_ann": ann["retest_first"] - _acc(lif, first, "exam", device),
    }
    return {"seed": seed, "mode": mode, "lambda": lam, "epochs": epochs, "ann": ann, "after_convert": conv}


def _one(seed: int, lam: float, epochs: int) -> dict:
    return {
        "baseline": _run(seed, 0.0, epochs, "baseline"),
        "ewc": _run(seed, lam, epochs, "ewc"),
        "freeze_old_rows": _run(seed, 0.0, epochs, "freeze_old_rows"),
        "freeze_old_rows_ewc": _run(seed, lam, epochs, "freeze_old_rows_ewc"),
    }


def _agg(per_seed: dict[int, dict]) -> dict:
    """逐臂对多种子求均值（×20，即 /20 的题数口径）。"""
    arms = ["baseline", "ewc", "freeze_old_rows", "freeze_old_rows_ewc"]
    out = {}
    for arm in arms:
        vals = {"exam_first": [], "exam_second": [], "retest_first": [], "conv_retest": []}
        for s, res in per_seed.items():
            a = res[arm]
            vals["exam_first"].append(a["ann"]["exam_first"])
            vals["exam_second"].append(a["ann"]["exam_second"])
            vals["retest_first"].append(a["ann"]["retest_first"])
            vals["conv_retest"].append(a["after_convert"]["retest_first"])
        out[arm] = {
            "n": len(per_seed),
            "exam_first": sum(vals["exam_first"]) / len(vals["exam_first"]),
            "exam_second": sum(vals["exam_second"]) / len(vals["exam_second"]),
            "retest_first": sum(vals["retest_first"]) / len(vals["retest_first"]),
            "conv_retest": sum(vals["conv_retest"]) / len(vals["conv_retest"]),
            "seeds": sorted(per_seed),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="包乙防遗忘探针")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=0, help=">0 时跑 0..seeds-1 并聚合")
    ap.add_argument("--lambda-ewc", type=float, default=100.0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--write-latest", action="store_true")
    args = ap.parse_args()

    seeds = list(range(args.seeds)) if args.seeds > 0 else [args.seed]
    per_seed = {s: _one(s, args.lambda_ewc, args.epochs) for s in seeds}
    base = per_seed[seeds[0]]["baseline"]["ann"]["retest_first"]
    payload = {
        "schema": "chendong-yi-ewc-probe-v0",
        "ok": True,
        "has_neural_substrate": False,
        "official_gate": False,
        "note": "推进面。官方乙（顺序学后10）回考0；本探针试 EWC / 冻结旧类输出行看能否抬起回考。不翻基底，不改官方乙记录。",
        "encode": "char-ngram",
        "arms": per_seed[seeds[0]] if len(seeds) == 1 else None,
        "aggregate": _agg(per_seed),
        "retest_lifted_by": [
            k for k, a in _agg(per_seed).items() if k != "baseline" and a["retest_first"] > _agg(per_seed)["baseline"]["retest_first"]
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.write_latest:
        OUTBOX.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
