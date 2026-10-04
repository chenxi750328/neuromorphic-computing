"""O9 乙：网自己分组、组间不共享梯度、线索选组召回。不写门禁。"""
from __future__ import annotations

import torch
import torch.nn as nn

from s5_o9b_engram import EngramGroups, B8_TAU


def _mk_encoder(dim: int = 4, table: dict | None = None):
    table = table or {}

    def enc(text: str) -> torch.Tensor:
        v = torch.tensor(table.get(text, [1.0] + [0.0] * (dim - 1)))
        n = v.norm()
        return v / n if float(n) > 0 else v

    return enc


def test_similar_inputs_share_group_dissimilar_grow_new() -> None:
    table = {
        "a": [1.0, 0.0, 0.0, 0.0],
        "a2": [0.99, 0.1, 0.0, 0.0],   # 与 a 很像
        "b": [0.0, 1.0, 0.0, 0.0],     # 与 a 不像
    }
    eng = EngramGroups(_mk_encoder(4, table), n_cls=3, tau=B8_TAU)
    g_a = eng.assign("a", eng.encode("a"))
    g_a2 = eng.assign("a2", eng.encode("a2"))
    g_b = eng.assign("b", eng.encode("b"))
    assert g_a == g_a2, "很像的应归同一组"
    assert g_b != g_a, "不像的应新长一组"
    assert len(eng.members) == 2


def test_tau_is_b8_threshold() -> None:
    assert B8_TAU == 0.15
    eng = EngramGroups(_mk_encoder(), tau=B8_TAU)
    assert eng.tau == 0.15


def test_recall_group_picks_nearest_prototype() -> None:
    table = {
        "a": [1.0, 0.0, 0.0, 0.0],
        "b": [0.0, 1.0, 0.0, 0.0],
        "cue_a": [0.95, 0.05, 0.0, 0.0],
        "cue_b": [0.05, 0.95, 0.0, 0.0],
    }
    eng = EngramGroups(_mk_encoder(4, table), n_cls=2)
    eng.assign("a", eng.encode("a"))
    eng.assign("b", eng.encode("b"))
    ga = eng.recall_group(eng.encode("cue_a"))
    gb = eng.recall_group(eng.encode("cue_b"))
    assert ga != gb, "不同线索应选不同组"


def test_only_assigned_group_head_gets_gradient() -> None:
    """一条样本只改它所属组的读出头，别的组不动——不是把梯度乘 0，是不经过它们。"""
    table = {
        "g0": [1.0, 0.0, 0.0, 0.0],
        "g0b": [0.99, 0.05, 0.0, 0.0],   # 与 g0 同组
        "g1": [0.0, 1.0, 0.0, 0.0],
    }
    enc = _mk_encoder(4, table)
    eng = EngramGroups(enc, n_cls=3)
    enc_opt = torch.optim.Adam([nn.Parameter(torch.zeros(1))], lr=0.0)
    eng.assign("g0", enc("g0"))
    eng.assign("g1", enc("g1"))
    w1_before = eng.heads[1].weight.detach().clone()
    eng.train_one("g0b", enc("g0b"), 0, enc_opt)  # 归到组 0
    assert torch.equal(eng.heads[1].weight, w1_before), "未被分到的组不应变动"


def test_new_group_grows_a_head() -> None:
    eng = EngramGroups(lambda t: torch.ones(4) / 2.0, n_cls=3)
    assert len(eng.heads) == 0
    eng.assign("x", torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert len(eng.heads) == 1
    eng.assign("y", torch.tensor([0.0, 1.0, 0.0, 0.0]))
    assert len(eng.heads) == 2


def main() -> int:
    test_similar_inputs_share_group_dissimilar_grow_new()
    test_tau_is_b8_threshold()
    test_recall_group_picks_nearest_prototype()
    test_only_assigned_group_head_gets_gradient()
    test_new_group_grows_a_head()
    print("PASS test_s5_o9b_probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
