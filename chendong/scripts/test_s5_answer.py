"""答案突触写的是字串，损失打在字上，不打在 20 类序号上。"""
from __future__ import annotations

import os

os.environ.setdefault("PYTHONHASHSEED", "0")

import torch
import torch.optim as optim
from torch.nn import functional as F

from chendong_exam_facts import _facts
from s5_answer import (
    STOP,
    STOP_MARGIN,
    AnswerReadout,
    answer_symbols,
    answer_tick_loss,
    decode_answer,
    encode_answer,
)
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard, run_one_sample_tick_loop
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop
from s5_b4_latency import make_b5_lif


def test_content_tick_must_clear_stop_by_one() -> None:
    logits = torch.zeros(1, 4)
    stop_id = 3
    short = answer_tick_loss(logits, 0, stop_id)
    ce = torch.nn.functional.cross_entropy(logits, torch.tensor([0]))
    assert abs(float(short - ce) - STOP_MARGIN) < 1e-5
    logits2 = logits.clone()
    logits2[0, 0] = STOP_MARGIN + 0.5
    cleared = answer_tick_loss(logits2, 0, stop_id)
    ce2 = torch.nn.functional.cross_entropy(logits2, torch.tensor([0]))
    assert abs(float(cleared - ce2)) < 1e-5
    logits3 = torch.zeros(1, 4)
    logits3[0, 0] = 2.0  # 正文字被顶高
    stop_loss = answer_tick_loss(logits3, stop_id, stop_id)
    ce_stop = torch.nn.functional.cross_entropy(logits3, torch.tensor([stop_id]))
    assert abs(float(stop_loss - ce_stop)) < 1e-5


def test_symbol_table_ends_with_stop_and_covers_every_answer() -> None:
    rows = _facts()
    symbols = answer_symbols(rows)
    assert symbols[-1] == STOP
    for rec in rows:
        assert encode_answer(rec["answer"], symbols)[0] == symbols.index(rec["answer"][0])
        assert len(encode_answer(rec["answer"], symbols)) == 8
    ids = encode_answer("12", symbols)
    assert decode_answer(ids, symbols) == "12"
    assert ids[2] == len(symbols) - 1


def test_one_broadcast_can_be_taught_to_spell_an_answer() -> None:
    symbols = answer_symbols(_facts())
    torch.manual_seed(0)
    head = AnswerReadout(symbols)
    opt = optim.Adam(head.parameters(), lr=0.05)
    broadcast = torch.randn(64)
    target = encode_answer("12", symbols)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros(())
        for t, idx in enumerate(target):
            loss = loss + F.cross_entropy(head.scores(broadcast, t), torch.tensor([idx]))
        loss.backward()
        opt.step()
    pred = [int(head.scores(broadcast, t).argmax(dim=-1).item()) for t in range(8)]
    assert decode_answer(pred, symbols) == "12"


def test_tick_loop_loss_hits_the_answer_synapse_not_the_class_head() -> None:
    symbols = answer_symbols(_facts())
    torch.manual_seed(0)
    head = AnswerReadout(symbols)
    b6 = B6FastLayer()
    b10 = B10Readout()
    v = torch.randn(1, 64, requires_grad=True)
    stats = run_one_sample_tick_loop(
        v, b6, b10, Blackboard(), make_b5_lif(beta=0.9),
        y=4, teach=True, t_steps=8,
        answer_head=head, answer_text="12",
    )
    assert stats["answer_text"] == decode_answer(
        [int(x) for x in stats["answer_ids"]], symbols
    )
    assert stats["answer_loss"] is not None
    stats["answer_loss"].backward()
    assert head.fc.weight.grad is not None
    assert float(head.fc.weight.grad.abs().sum()) > 0
    assert b10.fc.weight.grad is None


def test_previous_symbol_changes_the_scores_at_the_same_tick() -> None:
    symbols = answer_symbols(_facts())
    torch.manual_seed(0)
    head = AnswerReadout(symbols)
    r = torch.randn(64)
    a = head.scores(r, 1, torch.zeros(1, len(symbols)))
    b = head.scores(r, 1, torch.nn.functional.one_hot(torch.tensor([0]), len(symbols)).float())
    assert not torch.allclose(a, b)


def test_head_can_stop_after_one_char_using_the_previous_symbol() -> None:
    symbols = answer_symbols(_facts())
    torch.manual_seed(0)
    head = AnswerReadout(symbols)
    opt = torch.optim.Adam(head.parameters(), lr=0.05)
    first = symbols.index("4")
    stop = len(symbols) - 1
    r = torch.randn(64)
    targets = [first, stop, stop, stop]
    prev = None
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros(())
        prev = None
        for t, idx in enumerate(targets):
            logits = head.scores(r, t, prev)
            loss = loss + torch.nn.functional.cross_entropy(logits, torch.tensor([idx]))
            prev = torch.nn.functional.one_hot(torch.tensor([idx]), len(symbols)).float()
        loss.backward()
        opt.step()
    got = []
    prev = None
    for t in range(4):
        logits = head.scores(r, t, prev)
        idx = int(logits.argmax(dim=-1).item())
        got.append(idx)
        prev = torch.nn.functional.one_hot(torch.tensor([idx]), len(symbols)).float()
    assert decode_answer(got, symbols) == "4"


def test_rare_answer_chars_get_more_weight() -> None:
    from s5_answer import symbol_weights

    rows = _facts()
    symbols = answer_symbols(rows)
    w = symbol_weights(symbols, rows)
    assert w.shape[0] == len(symbols)
    # 正文字均值归一到 1；停字取正文字最大，会略抬高整体均值
    assert 0.9 < float(w.mean()) < 1.3
    # 高频字「3」「1」「0」的权重应低于只出现一次的字
    for hi in ("3", "1", "0"):
        assert float(w[symbols.index(hi)]) < 1.0
    rare = symbols.index("太")
    assert float(w[rare]) > 1.0
    assert float(w[symbols.index("3")]) < float(w[rare])
    # 停字取正文字里的最大权重，不被压
    assert abs(float(w[-1]) - float(w[:-1].max())) < 1e-6


def test_weighted_loss_pushes_against_the_common_char() -> None:
    from s5_answer import STOP_MARGIN, symbol_weights

    rows = _facts()
    symbols = answer_symbols(rows)
    w = symbol_weights(symbols, rows)
    stop_id = len(symbols) - 1
    common = symbols.index("3")
    target = symbols.index("太")
    logits = torch.zeros(1, len(symbols))
    logits[0, common] = STOP_MARGIN + 2.0  # 高频字被顶得很高
    plain = answer_tick_loss(logits, target, stop_id)
    weighted = answer_tick_loss(logits, target, stop_id, weight=w)
    assert float(weighted) > float(plain)


def test_tick_loop_applies_class_weight_to_answer_loss() -> None:
    """非 online 那条路（_run_protocol 走的）也要带上类别权重。"""
    from s5_answer import symbol_weights
    from s5_arch_blackboard import run_one_sample_tick_loop
    from s5_b4_latency import make_b5_lif
    from s5_vocab import build_vocab
    from chendong_exam_facts import _facts
    from chendong_n0_full_arch_train import _fresh_same_arch

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    s1, b6, b10, b14, b15, *_ = _fresh_same_arch(0, vocab, "char")

    def loss_of(weighted: bool) -> float:
        head = AnswerReadout(answer_symbols(rows))
        if weighted:
            head.class_weight = symbol_weights(head.symbols, rows)
        v = s1._b1a_b2a_b3(rows[0]["teach"], torch.device("cpu"))
        st = run_one_sample_tick_loop(
            v, b6, b10, Blackboard(), make_b5_lif(beta=0.9),
            y=None, teach=True, t_steps=8, answer_head=head, answer_text=rows[0]["answer"],
        )
        return float(st["answer_loss"])

    assert abs(loss_of(False) - loss_of(True)) > 1e-3


def test_aux_front_end_changes_the_scores_at_the_same_tick() -> None:
    symbols = answer_symbols(_facts())
    torch.manual_seed(0)
    head = AnswerReadout(symbols, extra_dim=64)
    r = torch.randn(64)
    a = head.scores(r, 1, None, torch.zeros(1, 64))
    b = head.scores(r, 1, None, torch.ones(1, 64))
    assert not torch.allclose(a, b)


def test_tick_loop_threads_the_aux_front_end_into_the_answer_loss() -> None:
    """答案突触多读的那份原句前端电流，必须真的进到每一拍损失里。"""
    from s5_vocab import build_vocab
    from chendong_n0_full_arch_train import _fresh_same_arch

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    s1, b6, b10, b14, b15, *_ = _fresh_same_arch(0, vocab, "char")
    v = s1._b1a_b2a_b3(rows[0]["teach"], torch.device("cpu"))

    def loss_of(extra: torch.Tensor) -> float:
        head = AnswerReadout(answer_symbols(rows), extra_dim=64)
        st = run_one_sample_tick_loop(
            v, b6, b10, Blackboard(), make_b5_lif(beta=0.9),
            y=None, teach=True, t_steps=8, answer_head=head,
            answer_text=rows[0]["answer"], answer_extra=extra,
        )
        return float(st["answer_loss"])

    assert abs(loss_of(v) - loss_of(torch.ones_like(v))) > 1e-4


def test_outer_loop_keeps_the_front_end_gradient_path_to_the_answer_head() -> None:
    """默认把前端电流「接上」给答案头：写字损失会顺这条反传路塑前端编码（换问法增益来源）。
    `answer_extra_detach=True` 是只作对照的开关，detach 掉增益消失。"""
    from s5_vocab import build_vocab
    from chendong_n0_full_arch_train import _fresh_same_arch

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])

    def seen_requires_grad(detach: bool) -> bool | None:
        s1, b6, b10, b14, b15, *_ = _fresh_same_arch(0, vocab, "char")
        head = AnswerReadout(answer_symbols(rows), extra_dim=64)
        seen: dict[str, bool] = {}
        orig = head.scores

        def spy(r64, t, prev=None, extra=None):
            if extra is not None:
                seen["requires_grad"] = bool(extra.requires_grad)
            return orig(r64, t, prev, extra)

        head.scores = spy  # type: ignore[assignment]
        v = s1._b1a_b2a_b3(rows[0]["teach"], torch.device("cpu"))
        run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=True, k_loop=6, answer_head=head, answer_text=rows[0]["answer"],
            answer_extra_detach=detach,
        )
        return seen.get("requires_grad")

    assert seen_requires_grad(False) is True, "默认接上，前端电流带梯度"
    assert seen_requires_grad(True) is False, "detach 开关应把前端电流切断梯度"


def test_slot_extra_feeds_the_top_slot_content_to_the_head() -> None:
    """answer_slot_extra 时，头每拍多读一份「当拍最高分亮槽的原始内容」。"""
    from s5_vocab import build_vocab
    from chendong_n0_full_arch_train import _fresh_same_arch

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    s1, b6, b10, b14, b15, *_ = _fresh_same_arch(0, vocab, "char")
    head = AnswerReadout(answer_symbols(rows), extra_dim=128)  # 64 前端 + 64 亮槽
    seen: dict[str, int] = {}
    orig = head.scores

    def spy(r64, t, prev=None, extra=None):
        if extra is not None:
            seen["dim"] = int(extra.shape[-1])
        return orig(r64, t, prev, extra)

    head.scores = spy  # type: ignore[assignment]
    v = s1._b1a_b2a_b3(rows[0]["teach"], torch.device("cpu"))
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=None, teach=True, k_loop=6, answer_head=head, answer_text=rows[0]["answer"],
        answer_slot_extra=True,
    )
    assert seen.get("dim") == 128


def test_blackboard_top_slot_is_the_highest_scoring_active_slot() -> None:
    bb = Blackboard()
    bb.slot_vec[3, :64] = torch.ones(64)
    bb.slot_score[3] = 0.2
    bb.slot_active[3] = True
    bb.slot_vec[5, :64] = torch.full((64,), 2.0)
    bb.slot_score[5] = 0.9
    bb.slot_active[5] = True
    top = bb.top_slot64(1)  # 硬读：只要最高分那条
    assert float(top[0]) == 2.0
    assert float(bb.broadcast64()[0]) != 2.0
    # 软读 k=2：两条按分数掺着给，单张不再是纯值
    soft = bb.top_slot64(2)
    assert 1.0 < float(soft[0]) < 2.0, soft[0]


def test_front_contrast_loss_is_optimizable_through_the_encoder() -> None:
    """显式对比约束要能反传到前端编码器（syn），把 loss 压下去。"""
    from s5_vocab import build_vocab
    from chendong_n0_full_arch_train import _fresh_same_arch, _front_contrast_loss

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    s1, *_ = _fresh_same_arch(0, vocab, "char")
    opt = torch.optim.Adam(s1.syn.parameters(), lr=0.05)
    dev = torch.device("cpu")
    before = float(_front_contrast_loss(s1, rows, dev))
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        loss = _front_contrast_loss(s1, rows, dev)
        loss.backward()
        opt.step()
    after = float(_front_contrast_loss(s1, rows, dev))
    assert after < before - 1e-3


def test_front_contrast_level_spike_uses_the_b5_representation() -> None:
    """level="spike" 走 B5 脉冲计数，与 current 是两条不同的对比路径，都能反传到编码器。"""
    from s5_vocab import build_vocab
    from chendong_n0_full_arch_train import _fresh_same_arch, _front_contrast_loss

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    s1, *_ = _fresh_same_arch(0, vocab, "char")
    dev = torch.device("cpu")
    cur = _front_contrast_loss(s1, rows, dev, level="current")
    spk = _front_contrast_loss(s1, rows, dev, level="spike")
    assert torch.isfinite(cur) and torch.isfinite(spk)
    assert abs(float(cur) - float(spk)) > 1e-6, "两条对比路径不应恒等"
    spk.backward()
    grad = s1.syn.weight.grad
    assert grad is not None and float(grad.abs().sum()) > 0, "spike 对比应能反传到字突触"


def test_front_contrast_tau_changes_the_loss() -> None:
    from s5_vocab import build_vocab
    from chendong_n0_full_arch_train import _fresh_same_arch, _front_contrast_loss

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    s1, *_ = _fresh_same_arch(0, vocab, "char")
    dev = torch.device("cpu")
    a = float(_front_contrast_loss(s1, rows, dev, tau=0.03))
    b = float(_front_contrast_loss(s1, rows, dev, tau=0.2))
    assert abs(a - b) > 1e-6, "不同温度应给出不同的对比损失"


def test_front_contrast_margin_pushes_the_nearest_other_teach_down() -> None:
    """加了边距项后，最近的非自己教句应被压到自己下面。"""
    from s5_vocab import build_vocab
    from chendong_n0_full_arch_train import _fresh_same_arch, _front_contrast_loss

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    s1, *_ = _fresh_same_arch(0, vocab, "char")
    opt = torch.optim.Adam(s1.syn.parameters(), lr=0.05)
    dev = torch.device("cpu")

    def gap() -> float:
        with torch.no_grad():
            teach = torch.stack([s1._b1a_b2a_b3(r["teach"], dev).squeeze(0) for r in rows])
            exam = torch.stack([s1._b1a_b2a_b3(r["exam"], dev).squeeze(0) for r in rows])
            teach = torch.nn.functional.normalize(teach, dim=-1)
            exam = torch.nn.functional.normalize(exam, dim=-1)
            sim = exam @ teach.t()
            self_sim = sim.diagonal()
            off = sim.clone()
            off.fill_diagonal_(float("-inf"))
            return float((self_sim - off.max(dim=-1).values).min())

    before = gap()
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = _front_contrast_loss(s1, rows, dev, margin=0.3)
        loss.backward()
        opt.step()
    assert gap() > before


if __name__ == "__main__":
    test_content_tick_must_clear_stop_by_one()
    test_symbol_table_ends_with_stop_and_covers_every_answer()
    test_rare_answer_chars_get_more_weight()
    test_weighted_loss_pushes_against_the_common_char()
    test_one_broadcast_can_be_taught_to_spell_an_answer()
    test_previous_symbol_changes_the_scores_at_the_same_tick()
    test_head_can_stop_after_one_char_using_the_previous_symbol()
    test_tick_loop_loss_hits_the_answer_synapse_not_the_class_head()
    test_tick_loop_applies_class_weight_to_answer_loss()
    test_aux_front_end_changes_the_scores_at_the_same_tick()
    test_tick_loop_threads_the_aux_front_end_into_the_answer_loss()
    test_outer_loop_keeps_the_front_end_gradient_path_to_the_answer_head()
    test_front_contrast_loss_is_optimizable_through_the_encoder()
    test_front_contrast_margin_pushes_the_nearest_other_teach_down()
    test_front_contrast_level_spike_uses_the_b5_representation()
    test_front_contrast_tau_changes_the_loss()
    test_slot_extra_feeds_the_top_slot_content_to_the_head()
    test_blackboard_top_slot_is_the_highest_scoring_active_slot()
    print("PASS")
