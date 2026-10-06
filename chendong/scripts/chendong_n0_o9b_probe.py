#!/usr/bin/env python3
"""O9 乙探针：网自己把新旧突触分开，不共享同一次梯度。

两臂：
  shared  20 条共一张 20 类读出，顺序学（现在这条式）
  o9b     分组联想突触；网络自己用 B8 新奇度（τ=0.15）决定何时新长一组；
          召回按线索（原型最近）选组。只有样本所属组的读出头吃梯度。

同一张考卷、从初值另起、种子 0/1/2。顺序学一遍后测：前 10 / 后 10 / 再考前 10（满分 10）。
不写检查点。不改 τ、λ、读出阈值。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from s5_arch_stage1 import ArchStage1
from s5_o9b_engram import EngramGroups
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))


def compare_vocab(rows):
    return build_vocab([r["teach"] for r in rows])


def _encoder(seed, vocab):
    torch.manual_seed(seed)
    return ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9, front="char")


def _encode(stage1, text):
    return stage1._b1a_b2a_b3(text, torch.device("cpu")).squeeze(0)


def _shared_train(seed, vocab, rows):
    stage1 = _encoder(seed, vocab)
    head = nn.Linear(64, 20)
    torch.manual_seed(seed + 1)
    nn.init.normal_(head.weight, std=0.02)
    nn.init.zeros_(head.bias)
    opt = torch.optim.Adam(list(stage1.syn.parameters()) + list(head.parameters()), lr=3e-3)
    for _epoch in range(EPOCHS):
        for rec in rows:
            v = _encode(stage1, rec["teach"])
            loss = F.cross_entropy(head(v.unsqueeze(0)), torch.tensor([int(rec["label"])]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return stage1, head


def _shared_hits(stage1, head, rows) -> int:
    n = 0
    for rec in rows:
        v = _encode(stage1, rec["exam"])
        with torch.no_grad():
            if int(head(v).argmax().item()) == int(rec["label"]):
                n += 1
    return n


def _o9b_train(seed, vocab, rows):
    stage1 = _encoder(seed, vocab)
    eng = EngramGroups(lambda t: _encode(stage1, t))
    enc_opt = torch.optim.Adam(stage1.syn.parameters(), lr=3e-3)
    for _epoch in range(EPOCHS):
        for rec in rows:
            v = _encode(stage1, rec["teach"])
            eng.train_one(rec["teach"], v, int(rec["label"]), enc_opt)
    return stage1, eng


def _o9b_hits(stage1, eng, rows) -> int:
    n = 0
    for rec in rows:
        v = _encode(stage1, rec["exam"])
        with torch.no_grad():
            if int(eng.recall_logits(v).argmax().item()) == int(rec["label"]):
                n += 1
    return n


def _one(seed, rows, vocab) -> dict:
    first, second = rows[:10], rows[10:]

    s1, head = _shared_train(seed, vocab, rows)
    shared = {
        "exam_first": _shared_hits(s1, head, first),
        "exam_second": _shared_hits(s1, head, second),
        "teach_first": _shared_hits(s1, head, [dict(r, exam=r["teach"]) for r in first]),
    }

    s2, eng = _o9b_train(seed, vocab, rows)
    o9b = {
        "exam_first": _o9b_hits(s2, eng, first),
        "exam_second": _o9b_hits(s2, eng, second),
        "teach_first": _o9b_hits(s2, eng, [dict(r, exam=r["teach"]) for r in first]),
        "n_groups": len(eng.members),
        "group_sizes": [len(m) for m in eng.members],
    }
    return {"seed": seed, "shared": shared, "o9b": o9b}


def main() -> None:
    rows = _facts()
    vocab = compare_vocab(rows)
    out = []
    for seed in SEEDS:
        rec = _one(seed, rows, vocab)
        out.append(rec)
        print(rec, flush=True)
    # 默认 3 种子写原证据路径；扩样本时另写 -5seed，不覆盖旧证据。
    fname = "n0-o9b-compare-latest.json" if len(SEEDS) == 3 else "n0-o9b-compare-5seed.json"
    path = OUTBOX / fname
    path.write_text(json.dumps({
        "schema": "n0-o9b-compare-v0",
        "note": f"O9乙：分组联想突触，网络自己用 B8 新奇度(τ=0.15)决定何时新长一组，召回按线索选组。共享前端。对比 shared（20 条共一张读出，顺序学）。8 epoch，{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}）。不写检查点，不改 τ/λ/读出阈值。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "tau": 0.15,
        "written_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "seeds": out,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
