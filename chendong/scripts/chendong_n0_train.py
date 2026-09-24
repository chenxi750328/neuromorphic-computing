#!/usr/bin/env python3
"""N0 字表方案两阶段训练：换表门 → 两阶段(旧行冻结+EWC) → 三数判定。

真源：docs/ops/N0架构与训练_高级模型设计_V0.md；评审必须改 4 条已按
docs/ops/N0架构与训练_高级模型评审_V0.md §四 采纳：
所有门槛基准改为同 seed、同协议、并排重跑的哈希臂，不引用任何历史数。

报告字段区分 gate（①②③+换表门）与 diagnostic（联合训只作参照栏）。
不许回放过门。不改 s5_encode.py / s5_substrate.py / s5_slow_fast.py / chendong_pack_jia.py。
不翻 hasNeuralSubstrate。
"""
from __future__ import annotations

import argparse
import json

import torch
from torch.nn import functional as F

from _paths import OUTBOX
from chendong_exam_facts import _acc, _facts, _train
from s5_embed_readout import EmbedLifReadout
from s5_substrate import SmallLifReadout
from s5_vocab import Vocab, build_vocab

OUT = OUTBOX / "n0-embed-train-latest.json"
N_CLS = 20
EPOCHS = 8
LR = 3e-3
LAMBDA_EWC = 100.0
OLD_ROWS = range(0, 10)


def _fresh_hash(seed: int, device: torch.device) -> tuple[SmallLifReadout, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    net = SmallLifReadout(n_cls=N_CLS).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    return net, opt


def _fresh_embed(
    vocab: Vocab, seed: int, device: torch.device
) -> tuple[EmbedLifReadout, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    net = EmbedLifReadout(vocab, d_h=64, n_cls=N_CLS, t=8, beta=0.9).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    return net, opt


def _acc_embed(net: EmbedLifReadout, rows: list[dict], field: str) -> float:
    if not rows:
        return 0.0
    hit = 0
    net.eval()
    with torch.no_grad():
        for rec in rows:
            net.write(rec[field])
            pred = int(net.read().argmax(dim=-1).item())
            if pred == int(rec["label"]):
                hit += 1
    return hit / len(rows)


def _train_embed(net: EmbedLifReadout, opt, rows: list[dict], field: str, epochs: int) -> None:
    net.train()
    for _ in range(epochs):
        for rec in rows:
            net.write(rec[field])
            y = torch.tensor([int(rec["label"])])
            net.update(y, opt)


def _compute_fisher(net: EmbedLifReadout, rows: list[dict], field: str) -> dict[str, torch.Tensor]:
    fisher = {n: torch.zeros_like(p) for n, p in net.named_parameters() if p.requires_grad}
    net.eval()
    for rec in rows:
        net.zero_grad(set_to_none=True)
        net.write(rec[field])
        y = torch.tensor([int(rec["label"])])
        loss = F.cross_entropy(net.read(), y)
        loss.backward()
        for n, p in net.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += p.grad.detach() ** 2
    for n in fisher:
        fisher[n] /= max(len(rows), 1)
    return fisher


def _train_embed_ewc(
    net: EmbedLifReadout,
    opt,
    rows: list[dict],
    field: str,
    epochs: int,
    fisher: dict[str, torch.Tensor],
    theta_star: dict[str, torch.Tensor],
    lam: float,
) -> None:
    net.train()
    named = dict(net.named_parameters())
    for _ in range(epochs):
        for rec in rows:
            opt.zero_grad(set_to_none=True)
            net.write(rec[field])
            y = torch.tensor([int(rec["label"])])
            loss = F.cross_entropy(net.read(), y)
            ewc = torch.zeros((), dtype=loss.dtype)
            for n, f in fisher.items():
                p = named[n]
                ewc = ewc + (f * (p - theta_star[n]) ** 2).sum()
            (loss + lam * ewc).backward()
            opt.step()


def run_one_seed(seed: int, vocab: Vocab, device: torch.device, epochs: int = EPOCHS) -> dict:
    rows = _facts()
    first, second = rows[:10], rows[10:]

    # --- 换表门：联合训，字表 vs 哈希，同 seed 同协议并排重跑 ---
    net_ej, opt_ej = _fresh_embed(vocab, seed, device)
    _train_embed(net_ej, opt_ej, first + second, "teach", epochs)
    embed_joint = {
        "exam_first": _acc_embed(net_ej, first, "exam"),
        "exam_second": _acc_embed(net_ej, second, "exam"),
    }

    net_hj, opt_hj = _fresh_hash(seed, device)
    _train(net_hj, opt_hj, first + second, "teach", device, epochs)
    hash_joint = {
        "exam_first": _acc(net_hj, first, "exam", device),
        "exam_second": _acc(net_hj, second, "exam", device),
    }

    vocab_gate_pass = (
        embed_joint["exam_first"] >= hash_joint["exam_first"]
        and embed_joint["exam_second"] >= hash_joint["exam_second"]
    )

    # --- 并排哈希顺序学基准（A_bptt 同协议），同 seed，作①②③过门基准 ---
    net_hs, opt_hs = _fresh_hash(seed, device)
    _train(net_hs, opt_hs, first, "teach", device, epochs)
    hash_seq_1 = _acc(net_hs, first, "exam", device)
    _train(net_hs, opt_hs, second, "teach", device, epochs)
    hash_seq = {
        "exam_first": hash_seq_1,
        "exam_second": _acc(net_hs, second, "exam", device),
        "retest_first": _acc(net_hs, first, "exam", device),
    }

    # --- 字表两阶段：旧行冻结 + EWC，不重看旧样本 ---
    net, opt = _fresh_embed(vocab, seed, device)
    _train_embed(net, opt, first, "teach", epochs)
    exam_first = _acc_embed(net, first, "exam")

    fisher = _compute_fisher(net, first, "teach")
    theta_star = {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}

    net.freeze_fc2_rows(OLD_ROWS)
    _train_embed_ewc(net, opt, second, "teach", epochs, fisher, theta_star, LAMBDA_EWC)
    exam_second = _acc_embed(net, second, "exam")
    retest_first = _acc_embed(net, first, "exam")

    embed_seq = {
        "exam_first": exam_first,
        "exam_second": exam_second,
        "retest_first": retest_first,
    }

    # --- 判定线（评审必须改 4 条：全部改成同跑并排基准，不引用历史数）---
    line1_pass = embed_seq["exam_first"] >= hash_seq["exam_first"]
    line2_pass = embed_seq["exam_second"] > hash_seq["exam_second"]
    line3_pass = embed_seq["retest_first"] > hash_seq["retest_first"]

    return {
        "seed": seed,
        "ok": bool(vocab_gate_pass and line1_pass and line2_pass and line3_pass),
        "gate": {
            "vocab_gate_pass": vocab_gate_pass,
            "line1_exam_first_pass": line1_pass,
            "line2_exam_second_pass": line2_pass,
            "line3_retest_first_pass": line3_pass,
            "embed_seq": embed_seq,
            "hash_seq_paired": hash_seq,
        },
        "diagnostic": {
            "embed_joint": embed_joint,
            "hash_joint_paired": hash_joint,
            "note": "joint 只是非顺序上界参照栏，不作过门判据",
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="N0 字表两阶段训练（EWC+旧行冻结）")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)

    device = torch.device("cpu")
    vocab = build_vocab()

    per_seed = [run_one_seed(seed, vocab, device, args.epochs) for seed in args.seeds]
    all_pass = all(r["ok"] for r in per_seed)
    seed0_pass = per_seed[0]["ok"] if per_seed else False

    payload = {
        "schema": "chendong-n0-embed-train-v0",
        "ok": all_pass,
        "seed0_only_pass": bool(seed0_pass and not all_pass),
        "has_neural_substrate": False,
        "object": "N0",
        "encode": "char-vocab-idf",
        "vocab_size": vocab.size,
        "n_cls": N_CLS,
        "epochs": args.epochs,
        "lambda_ewc": LAMBDA_EWC,
        "seeds": per_seed,
        "note": (
            "过门线全部为同 seed 同协议并排重跑哈希臂，不引用历史数。"
            "joint 联合训只是诊断参照栏。回放不入过门。不翻基底。"
        ),
    }
    from pathlib import Path

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.gate:
        return 0 if all_pass else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
