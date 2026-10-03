"""查黑板广播为什么丢事实：拿广播和「最高分那一条亮槽」比。

前端 v64 的同事实余弦 0.702、跨事实 0.059（最近邻命中 18/20）；到黑板广播
r64 变成 0.766 / 0.512（命中 13/20）。广播是多个亮槽按分加权求和，怀疑是这个
混合把事实抹平了。这个探针分别量：前端 v64、黑板广播、最高分亮槽 的分离度。
"""
from __future__ import annotations

import statistics as S

import torch

from _paths import DATA
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import _fresh_same_arch
from s5_answer import AnswerReadout
from s5_arch_blackboard import Blackboard
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif
from s5_vocab import build_vocab

CKPT = "n0-answer-spell-20261002-seed0-e160-prev-w.pt"


class RecordingBoard(Blackboard):
    """跟黑板一样，只是每次广播时把「最高分那条亮槽」也记下。"""

    def __init__(self) -> None:
        super().__init__()
        self.top_slots: list[torch.Tensor] = []

    def broadcast64(self) -> torch.Tensor:
        out = super().broadcast64()
        if bool(self.slot_active.any()):
            idx = self.slot_active.nonzero(as_tuple=False).view(-1)
            j = int(self.slot_score[idx].argmax())
            self.top_slots.append(self.slot_vec[idx[j], :64].detach().clone())
        else:
            self.top_slots.append(torch.zeros(64))
        return out


def _cos(a, b) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def main() -> int:
    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    st = torch.load(DATA / "body" / CKPT, map_location="cpu", weights_only=False)
    s1, b6, b10, b14, b15, *_ = _fresh_same_arch(0, vocab, "char")
    s1.load_state_dict(st["stage1"])
    b6.load_state_dict(st["b6"])
    b10.load_state_dict(st["b10"])
    b14.load_state_dict(st["b14"])
    b15.load_state_dict(st["b15"])
    head = AnswerReadout(st["symbols"])
    head.load_state_dict(st["answer_head"])
    dev = torch.device("cpu")

    print("检查点", CKPT)

    # 取第 0 拍：v64 不用跑外层；广播/最高分亮槽跑一次外层取第一拍
    def tick0(text: str):
        v = s1._b1a_b2a_b3(text, dev)
        bb = RecordingBoard()
        with torch.no_grad():
            out = run_outer_loop(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                                 y=None, teach=False, k_loop=6, answer_head=head)
        return v.flatten(), out["tick_r64"][0].flatten(), bb.top_slots[0].flatten()

    V = {r["id"]: (tick0(r["teach"]), tick0(r["exam"])) for r in rows}
    for name, pick in (("v64 前端电流", 0), ("r64 黑板广播", 1), ("最高分亮槽 ", 2)):
        same = [_cos(a[pick], b[pick]) for a, b in V.values()]
        other = [_cos(b[pick], c[pick]) for i, (a, b) in V.items() for j, (c, d) in V.items() if j != i]
        hit = sum(1 for i, (a, b) in V.items()
                  if max(V, key=lambda j: _cos(b[pick], V[j][0][pick])) == i)
        print(f"{name}: 同事实 {S.mean(same):.3f} | 跨事实 {S.mean(other):.3f} | "
              f"差 {S.mean(same)-S.mean(other):+.3f} | 最近邻命中 {hit}/20")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
