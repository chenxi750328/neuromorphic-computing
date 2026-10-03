"""前端编码器把事实分开了吗：量考卷问法电流离自己教句/别人教句的距离。

对每条事实，取「教句的前端 64 维电流」和「考卷问法的前端 64 维电流」（都已 L2 归一），
算同事实余弦、异事实余弦，以及最近邻命中（考卷问法的 argmax 邻居是不是自己的教句）。
这个量独立于下游写字成绩，用来判断对比项/写字辅助监督有没有真把事实分开。
"""
from __future__ import annotations

import json
import os

import torch

from _paths import DATA, OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import _fresh_same_arch
from s5_vocab import build_vocab

CKPT = os.environ.get("NEURO_FRONT_CKPT", "n0-answer-spell-20261002-seed0-e80-prev-w.pt")


def _stage1(ckpt: str):
    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    st = torch.load(DATA / "body" / ckpt, map_location="cpu", weights_only=False)
    s1, *_ = _fresh_same_arch(0, vocab, "char")
    s1.load_state_dict(st["stage1"])
    s1.idf_pow = float(st.get("idf_pow", 1.0))
    s1.eval()
    return rows, s1


def probe(ckpt: str) -> dict:
    rows, s1 = _stage1(ckpt)
    dev = torch.device("cpu")
    with torch.no_grad():
        teach = torch.stack([s1._b1a_b2a_b3(r["teach"], dev).squeeze(0) for r in rows])
        exam = torch.stack([s1._b1a_b2a_b3(r["exam"], dev).squeeze(0) for r in rows])
    teach = torch.nn.functional.normalize(teach, dim=-1)
    exam = torch.nn.functional.normalize(exam, dim=-1)
    sim = exam @ teach.t()  # [20, 20]
    diag = sim.diagonal().clone()
    cross = (sim.sum() - diag.sum()) / (len(rows) * (len(rows) - 1))
    nn = sim.argmax(dim=-1)  # 含对角：同事实余弦应最高，命中自己
    hit = int((nn == torch.arange(len(rows))).sum().item())
    teach_nn = (teach @ teach.t()).argmax(dim=-1)
    teach_hit = int((teach_nn == torch.arange(len(rows))).sum().item())
    return {
        "checkpoint": ckpt,
        "same_fact_mean": float(diag.mean()),
        "cross_fact_mean": float(cross),
        "nn_hit": f"{hit}/{len(rows)}",
        "nn_hit_frac": hit / len(rows),
        "teach_self_nn_hit": f"{teach_hit}/{len(rows)}",
        "per_row_nn": {
            f"f{i:02d}({rows[i].get('label')})": f"f{int(nn[i]):02d}({rows[int(nn[i])].get('label')})"
            for i in range(len(rows))
        },
    }


def main() -> None:
    out = probe(CKPT)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    (OUTBOX / f"n0-front-separation-{CKPT.replace('.pt', '')}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
