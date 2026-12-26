#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""issue #4 关键消融：B2a/B3 前端 + 线性/MLP 读出（不过慢核/黑板/外层循环）。

同两阶段协议：先教 0–9（只训前端 + 读出），再冻结读出旧 10 行 + Fisher EWC（λ=100）
教 10–19；用与完整架构相同的考卷（20 条事实的 exam 问法），答对 = 预测 label 的答案串
与标准答案逐字相同（与 e2331ff 后的答案串口径一致）。只作对照，不写检查点、不改现有网。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from _paths import OUTBOX
from chendong_exam_facts import _facts
from s5_arch_stage1 import ArchStage1
from s5_vocab import build_vocab

EPOCHS = 8
LAMBDA_EWC = 100.0
N_CLS = 20


def make_readout(kind: str) -> nn.Module:
    if kind == "linear":
        return nn.Linear(64, N_CLS)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, N_CLS))
    raise ValueError(kind)


def front_of(stage1, text: str, device: torch.device) -> torch.Tensor:
    return stage1._b1a_b2a_b3(text, device).squeeze(0)


def eval_rows(stage1, readout, rows: list[dict], all_rows: list[dict], field: str, device) -> float:
    stage1.eval(); readout.eval()
    answer_by_label = {int(r["label"]): r["answer"] for r in all_rows}
    hit = 0
    with torch.no_grad():
        for rec in rows:
            v = front_of(stage1, rec[field], device)
            pred = int(readout(v.unsqueeze(0)).argmax(dim=-1).item())
            if answer_by_label.get(pred) == rec["answer"]:
                hit += 1
    stage1.train(); readout.train()
    return hit / len(rows)


def fisher_diag(params: list[torch.nn.Parameter], stage1, readout, rows, device) -> list[torch.Tensor]:
    out = [torch.zeros_like(p) for p in params]
    for rec in rows:
        v = front_of(stage1, rec["teach"], device)
        loss = F.cross_entropy(readout(v.unsqueeze(0)), torch.tensor([int(rec["label"])]))
        grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
        for i, g in enumerate(grads):
            if g is not None:
                out[i] += g.detach() ** 2
    return [f / max(len(rows), 1) for f in out]


def run_seed(seed: int, kind: str, epochs: int, device) -> dict:
    rows = _facts()
    first, second = rows[:10], rows[10:]
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(seed)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9, front="char", idf_pow=1.0).to(device)
    readout = make_readout(kind).to(device)
    params = list(stage1.syn.parameters()) + list(readout.parameters())
    opt = torch.optim.Adam(params, lr=3e-3, weight_decay=0.0)

    stage1.train(); readout.train()
    for _ep in range(epochs):
        for rec in first:
            opt.zero_grad(set_to_none=True)
            v = front_of(stage1, rec["teach"], device)
            loss = F.cross_entropy(readout(v.unsqueeze(0)), torch.tensor([int(rec["label"])], device=device))
            loss.backward()
            opt.step()

    exam_first_pre = eval_rows(stage1, readout, first, rows, "exam", device)
    fisher = fisher_diag(params, stage1, readout, first, device)
    theta = [p.detach().clone() for p in params]

    for _ep in range(epochs):
        for rec in second:
            opt.zero_grad(set_to_none=True)
            v = front_of(stage1, rec["teach"], device)
            loss = F.cross_entropy(readout(v.unsqueeze(0)), torch.tensor([int(rec["label"])], device=device))
            ewc = sum((f * (p - t) ** 2).sum() for f, p, t in zip(fisher, params, theta))
            (loss + LAMBDA_EWC * ewc).backward()
            # 冻结读出旧 10 行（与完整架构的冻旧行同口径）
            last = readout if isinstance(readout, nn.Linear) else readout[-1]
            if last.weight.grad is not None:
                last.weight.grad[:10] = 0.0
            if last.bias.grad is not None:
                last.bias.grad[:10] = 0.0
            opt.step()

    return {
        "seed": seed,
        "readout": kind,
        "exam_first_pre": exam_first_pre,
        "exam_first": eval_rows(stage1, readout, first, rows, "exam", device),
        "exam_second": eval_rows(stage1, readout, second, rows, "exam", device),
        "retest_first": eval_rows(stage1, readout, first, rows, "exam", device),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    seeds = [int(x) for x in args.seeds.split(",")]
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "protocol": {"source": "有头", "readouts": ["linear", "mlp"], "epochs": args.epochs,
                        "lambda_ewc": LAMBDA_EWC, "seeds": seeds, "n_facts": N_CLS,
                        "note": "仅 B2a/B3 前端 + 读出；不过慢核/黑板/外层循环；答案串精确匹配口径"},
           "results": []}
    for kind in ("linear", "mlp"):
        for s in seeds:
            r = run_seed(s, kind, args.epochs, device)
            out["results"].append(r)
            print(f"{kind} seed={s}: pre={r['exam_first_pre']:.2f} line1={r['exam_first']:.2f} "
                  f"line2={r['exam_second']:.2f} line3={r['retest_first']:.2f}", flush=True)
    summary = {}
    for kind in ("linear", "mlp"):
        rs = [r for r in out["results"] if r["readout"] == kind]
        summary[kind] = {k: round(sum(r[k] for r in rs) / len(rs), 3) for k in
                         ("exam_first_pre", "exam_first", "exam_second", "retest_first")}
    out["summary"] = summary
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    OUTBOX.mkdir(parents=True, exist_ok=True)
    jp = OUTBOX / "n0-ablation-front-readout.json"
    jp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", jp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
