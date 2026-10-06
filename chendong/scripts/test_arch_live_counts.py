"""自检计数：命题门挡下次数、命题产出比例、三块突触变化。不进考试三数。"""
from __future__ import annotations

from chendong_n0_full_arch_train import (
    _absorb,
    _empty_live,
    _publish_gate,
    _six_checks,
    _summarize_live,
)


def test_prop_gate_blocks_are_counted_separately() -> None:
    acc = _empty_live()
    _absorb(
        acc,
        {
            "k_stop": 2,
            "stop_reason": "H2",
            "n_propositions": 1,
            "halt_history": [0.25],
            "per_step": [
                {"k": 1, "halt_k": 0.25},
                {"k": 2, "stop": "H2_prop_gate_fail", "pg1": False, "pg2": True},
            ],
        },
    )
    summary = _summarize_live(acc, wp=0.1, wg=0.0, wh=0.2)
    assert summary["pg1_block"] == 1
    assert summary["pg2_block"] == 0
    assert summary["prop_yield"] == 0.5
    assert summary["h2"] == 1
    assert summary["loop_live_d"] is False
    assert summary["k_stop_counts"] == {"2": 1}


def test_six_checks_fail_when_surprise_does_not_fall() -> None:
    six = _six_checks(
        t_info=True,
        delta_wf=0.2,
        m_means=[0.9, 0.6, 0.8],
        surprise_means=[0.4, 0.5, 0.3],
        blocked=3,
        candidates=10,
        samples=4,
        samples_with_repl=1,
        max_active=8,
        slots_used=10,
        consol_differ=True,
        loop_a=True,
        loop_b=True,
        loop_c=True,
        loop_d=True,
    )
    assert six["FAST-LIVE"] is False
    assert six["NG-LIVE"] is True
    assert six["all_six"] is False


def test_phase2_surprise_must_fall_when_it_is_recorded() -> None:
    """后 10 条记下了惊讶时，也要逐遍下降。没记下时，仍只看前 10 条。"""
    base = dict(
        t_info=True,
        delta_wf=0.2,
        m_means=[0.9, 0.6],
        surprise_means=[0.8, 0.4],
        blocked=3,
        candidates=10,
        samples=4,
        samples_with_repl=1,
        max_active=8,
        slots_used=10,
        consol_differ=True,
        loop_a=True,
        loop_b=True,
        loop_c=True,
        loop_d=True,
    )
    assert _six_checks(**base)["FAST-LIVE"] is True
    assert _six_checks(**base, surprise_means_phase2=[])["FAST-LIVE"] is True
    fell = _six_checks(**base, surprise_means_phase2=[0.9, 0.5])
    assert fell["FAST-LIVE"] is True
    assert fell["surprise_epoch_means_phase2"] == [0.9, 0.5]
    stuck = _six_checks(**base, surprise_means_phase2=[0.97, 0.971])
    assert stuck["FAST-LIVE"] is False
    assert stuck["all_six"] is False
    one = _six_checks(**base, surprise_means_phase2=[0.9])
    assert one["FAST-LIVE"] is False


def test_fast_check_uses_surprise_not_abs_m() -> None:
    """快层要 Wf 离开初值，并且惊讶逐遍下降。|m| 回升仍然可以过。Wf 没动、惊讶持平、只教一遍，都不过。"""

    def once(**overrides):
        base = dict(
            t_info=True,
            delta_wf=0.2,
            m_means=[0.1, 0.4, 0.9],
            surprise_means=[0.8, 0.5, 0.2],
            blocked=3,
            candidates=10,
            samples=4,
            samples_with_repl=1,
            max_active=8,
            slots_used=10,
            consol_differ=True,
            loop_a=True,
            loop_b=True,
            loop_c=True,
            loop_d=True,
        )
        base.update(overrides)
        return _six_checks(**base)

    assert once()["FAST-LIVE"] is True
    assert once(delta_wf=0.0)["FAST-LIVE"] is False
    assert once(surprise_means=[0.5, 0.5, 0.4])["FAST-LIVE"] is False
    assert once(surprise_means=[0.4], m_means=[0.2])["FAST-LIVE"] is False


def test_time_reversal_changes_scores_and_leaves_weights() -> None:
    """同一句的 8 拍倒过来再跑，20 类分数要变。这一下不改字突触、快层和读出。时间这条不过，六条就不过。"""
    import torch
    from chendong_exam_facts import _facts
    from chendong_n0_full_arch_train import _fresh_same_arch, _t_info_score_changes
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    stage1, b6, b10, *_rest = _fresh_same_arch(0, vocab, "char")
    before = {
        "syn": stage1.syn.weight.detach().clone(),
        "idf": stage1.idf_by_id.detach().clone(),
        "wf": b6.Wf.detach().clone(),
        "e": b6.e.detach().clone(),
        "w": b10.fc.weight.detach().clone(),
        "b": b10.fc.bias.detach().clone(),
    }
    changed = _t_info_score_changes(
        stage1, b6, b10, rows[0]["teach"], torch.device("cpu")
    )
    assert changed is True
    assert torch.equal(stage1.syn.weight.detach(), before["syn"])
    assert torch.equal(stage1.idf_by_id.detach(), before["idf"])
    assert torch.equal(b6.Wf.detach(), before["wf"])
    assert torch.equal(b6.e.detach(), before["e"])
    assert torch.equal(b10.fc.weight.detach(), before["w"])
    assert torch.equal(b10.fc.bias.detach(), before["b"])

    failed = _six_checks(
        t_info=False,
        delta_wf=0.2,
        m_means=[0.9, 0.6],
        surprise_means=[0.5, 0.4],
        blocked=3,
        candidates=10,
        samples=4,
        samples_with_repl=1,
        max_active=8,
        slots_used=10,
        consol_differ=True,
        loop_a=True,
        loop_b=True,
        loop_c=True,
        loop_d=True,
    )
    assert failed["T-INFO"] is False
    assert failed["all_six"] is False


def test_board_and_block_rate_fail_on_the_stated_edges() -> None:
    """挡住比例正好是 0 或 1 不过。同时亮 9 个、用过 33 个槽、一次都没换牌，也不过。正好 8 和 32 过。"""

    def once(**overrides):
        base = dict(
            t_info=True,
            delta_wf=0.2,
            m_means=[0.9, 0.6],
            surprise_means=[0.5, 0.4],
            blocked=3,
            candidates=10,
            samples=4,
            samples_with_repl=1,
            max_active=8,
            slots_used=32,
            consol_differ=True,
            loop_a=True,
            loop_b=True,
            loop_c=True,
            loop_d=True,
        )
        base.update(overrides)
        return _six_checks(**base)

    ok = once()
    assert ok["NG-LIVE"] is True and ok["WS-LIVE"] is True and ok["all_six"] is True
    assert once(blocked=0)["NG-LIVE"] is False
    assert once(blocked=10, candidates=10)["NG-LIVE"] is False
    assert once(max_active=9)["WS-LIVE"] is False
    assert once(slots_used=33)["WS-LIVE"] is False
    assert once(samples_with_repl=0)["WS-LIVE"] is False
    assert once(max_active=8, slots_used=32)["WS-LIVE"] is True


def test_outer_loop_check_needs_all_four() -> None:
    """步数至少两种。有样本在第 6 步前因停机或没有命题停下。有样本走了一步以上。三块突触都离开初值。缺一条，外层自检不过。"""
    from chendong_n0_full_arch_train import _summarize_live

    def summary(stops, reasons, wp=0.1, wg=0.2, wh=0.3):
        acc = {
            "stop_reasons": list(reasons),
            "k_stops": list(stops),
            "n_outer_steps": sum(stops),
            "halt": [],
            "n_propositions": 1,
            "pg1_block": 0,
            "pg2_block": 0,
        }
        return _summarize_live(acc, wp, wg, wh)

    ok = summary([1, 3], ["H1", "H2"])
    assert ok["loop_live_a"] is True
    assert ok["loop_live_b"] is True
    assert ok["loop_live_c"] is True
    assert ok["loop_live_d"] is True

    same_step = summary([3, 3], ["H2", "H2"])
    assert same_step["loop_live_a"] is False
    assert same_step["loop_live_b"] is True
    assert same_step["loop_live_c"] is True

    only_cap = summary([2, 6], ["H3", "H3"])
    assert only_cap["loop_live_a"] is True
    assert only_cap["loop_live_c"] is True
    assert only_cap["loop_live_b"] is False

    halt_on_last = summary([6, 2], ["H1", "H3"])
    assert halt_on_last["loop_live_b"] is False

    early_only = summary([1], ["H2"])
    assert early_only["loop_live_b"] is True
    assert early_only["loop_live_c"] is False

    assert summary([1, 3], ["H1", "H2"], wp=0.0)["loop_live_d"] is False
    assert summary([1, 3], ["H1", "H2"], wg=0.0)["loop_live_d"] is False
    assert summary([1, 3], ["H1", "H2"], wh=0.0)["loop_live_d"] is False

    def as_six(row):
        return _six_checks(
            t_info=True,
            delta_wf=0.2,
            m_means=[0.5, 0.4],
            surprise_means=[0.5, 0.4],
            blocked=3,
            candidates=10,
            samples=2,
            samples_with_repl=1,
            max_active=8,
            slots_used=32,
            consol_differ=True,
            loop_a=row["loop_live_a"],
            loop_b=row["loop_live_b"],
            loop_c=row["loop_live_c"],
            loop_d=row["loop_live_d"],
        )

    assert as_six(ok)["LOOP-LIVE"] is True
    assert as_six(same_step)["LOOP-LIVE"] is False
    assert as_six(only_cap)["LOOP-LIVE"] is False
    assert as_six(early_only)["LOOP-LIVE"] is False


def test_stop_surprise_is_one_minus_the_correct_probability() -> None:
    """惊讶是 1 减正确类的比例。20 类一样时是 0.95。答准了接近 0，答错了接近 1。"""
    import torch
    from chendong_n0_full_arch_train import _stop_surprise

    even = _stop_surprise(torch.zeros(1, 20), y=3)
    assert abs(even - (1.0 - 1.0 / 20.0)) < 1e-6
    sure = torch.full((1, 20), -100.0)
    sure[0, 4] = 0.0
    assert abs(_stop_surprise(sure, y=4)) < 1e-5
    assert abs(_stop_surprise(sure, y=0) - 1.0) < 1e-5


def test_failed_self_check_withholds_exam_numbers() -> None:
    scores = {"exam_first_full_arch": 0.8, "line1_pass": True}
    withheld = _publish_gate(False, scores)
    assert withheld["published"] is False
    assert withheld["exam_first_full_arch"] is None
    assert withheld["line1_pass"] is None
    published = _publish_gate(True, scores)
    assert published["exam_first_full_arch"] == 0.8


def test_ties_fail_the_last_two_lines() -> None:
    """前 10 条打平可以通过。后 10 条和再考打平都算失败。"""
    from chendong_n0_full_arch_train import _compare_lines

    tied = _compare_lines(0.7, 0.7, 0.1, 0.1, 0.2, 0.2)
    assert tied == {"line1_pass": True, "line2_pass": False, "line3_pass": False}
    higher = _compare_lines(0.7, 0.7, 0.2, 0.1, 0.3, 0.2)
    assert higher == {"line1_pass": True, "line2_pass": True, "line3_pass": True}
    lower_first = _compare_lines(0.6, 0.7, 0.2, 0.1, 0.3, 0.2)
    assert lower_first["line1_pass"] is False


def _one_seed(seed: int, *, six: bool, lines: tuple[bool, bool, bool]) -> dict:
    return {
        "seed": seed,
        "arch_live": {"six_checks": {"all_six": six}},
        "gate": {
            "published": six,
            "line1_pass": lines[0] if six else None,
            "line2_pass": lines[1] if six else None,
            "line3_pass": lines[2] if six else None,
        },
    }


def test_three_seeds_all_required() -> None:
    """缺一个种子，或六条里缺一条，或后两条打平，都不算通过。"""
    from chendong_n0_full_arch_train import _three_seeds_pass

    ok = [_one_seed(s, six=True, lines=(True, True, True)) for s in (0, 1, 2)]
    assert _three_seeds_pass(ok) is True
    assert _three_seeds_pass(ok[:2]) is False
    missed = [_one_seed(0, six=False, lines=(True, True, True)), ok[1], ok[2]]
    assert _three_seeds_pass(missed) is False
    tied = [_one_seed(0, six=True, lines=(True, False, True)), ok[1], ok[2]]
    assert _three_seeds_pass(tied) is False


def test_exam_answer_is_the_stopped_step() -> None:
    """考试答案取停下来那一步的 20 类分数。前面某一步对了也不算。"""
    import torch

    import chendong_n0_full_arch_train as train
    from chendong_exam_facts import _facts
    from s5_arch_blackboard import B6FastLayer, B10Readout
    from s5_arch_outer_loop import B14Proposition, B15OuterLoop
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    rec = rows[0]
    label = int(rec["label"])
    other = (label + 1) % 20
    stopped = torch.full((1, 20), -10.0)
    stopped[0, other] = 5.0
    earlier = torch.full((1, 20), -10.0)
    earlier[0, label] = 5.0
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab)
    pieces = (stage1, B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop(), [rec], "exam")
    real = train.run_outer_loop

    def stub_wrong(*_args, **_kwargs):
        return {
            "final_logits": stopped,
            "per_step": [{"k": 1, "logits": earlier}, {"k": 2, "logits": stopped}],
            "k_stop": 2,
        }

    train.run_outer_loop = stub_wrong
    try:
        acc_wrong = train._acc_full_arch(*pieces)
    finally:
        train.run_outer_loop = real
    assert acc_wrong == 0.0

    stopped_right = torch.full((1, 20), -10.0)
    stopped_right[0, label] = 5.0

    def stub_right(*_args, **_kwargs):
        return {"final_logits": stopped_right, "per_step": [{"k": 1, "logits": earlier}], "k_stop": 1}

    train.run_outer_loop = stub_right
    try:
        acc_right = train._acc_full_arch(*pieces)
    finally:
        train.run_outer_loop = real
    assert acc_right == 1.0


def test_reworded_exam_encodes_the_exam_sentence() -> None:
    """换一种问法用考句。教句和考句不同时，送进外层的是考句。"""
    import torch

    import chendong_n0_full_arch_train as train
    from s5_arch_blackboard import B6FastLayer, B10Readout
    from s5_arch_outer_loop import B14Proposition, B15OuterLoop
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import UNK, Vocab

    vocab = Vocab(
        char_to_id={UNK: 0, "水": 1, "火": 2},
        df={"水": 1, "火": 1},
        n_sentences=2,
        built_at="t",
    )
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    with torch.no_grad():
        stage1.syn.weight.zero_()
        stage1.syn.weight[1, 0] = 1.0
        stage1.syn.weight[2, 1] = 1.0
    rows = [{"teach": "水", "exam": "火", "label": 0}]
    seen: list[torch.Tensor] = []
    flags: list[tuple] = []

    def stub(v, *_args, **kwargs):
        seen.append(v.detach().clone())
        flags.append((kwargs.get("teach"), kwargs.get("y")))
        logits = torch.zeros(1, 20)
        logits[0, 0] = 5.0
        return {"final_logits": logits}

    real = train.run_outer_loop
    train.run_outer_loop = stub
    try:
        acc = train._acc_full_arch(
            stage1,
            B6FastLayer(),
            B10Readout(),
            B14Proposition(),
            B15OuterLoop(),
            rows,
            "exam",
        )
    finally:
        train.run_outer_loop = real
    exam_v = stage1._b1a_b2a_b3("火", torch.device("cpu"))
    teach_v = stage1._b1a_b2a_b3("水", torch.device("cpu"))
    assert acc == 1.0
    assert len(seen) == 1
    assert torch.allclose(seen[0], exam_v)
    assert not torch.allclose(seen[0], teach_v)
    assert flags == [(False, None)]


def test_joint_scores_stay_out_of_the_gate() -> None:
    """联合参照的分数留在诊断栏。过门三数仍是分期那一套。"""
    import chendong_n0_full_arch_train as train

    def protocol(*_args, **_kwargs):
        return {
            "exam_first": 0.1,
            "exam_second": 0.1,
            "retest_first": 0.1,
            "k_stops": [1],
            "stop_reasons": ["H1"],
            "stage2_write_log_entries": 0,
            "write_log_entries": 0,
            "consol_live_pass": False,
            "n_entries_used": 0,
            "total_kl": 0.0,
            "diag_exam_first_after_replay": 0.1,
            "arch_live": {"six_checks": {"all_six": True}},
        }

    def joint(*_args, **_kwargs):
        return {"exam_first": 0.9, "exam_second": 0.9}

    saved = {"protocol": train._run_protocol, "joint": train._run_joint}
    train._run_protocol = protocol
    train._run_joint = joint
    try:
        out = train.run_stage1(0)
    finally:
        train._run_protocol = saved["protocol"]
        train._run_joint = saved["joint"]
    assert out["exam_first_full_arch"] == 0.1
    assert out["exam_second_full_arch"] == 0.1
    assert out["retest_first_full_arch"] == 0.1
    assert out["diagnostic"]["joint_char"]["exam_first"] == 0.9
    assert out["diagnostic"]["joint_char"]["exam_second"] == 0.9
    assert out["gate"]["exam_first_full_arch"] == 0.1


def test_diagnostic_readout_stays_out_of_the_gate() -> None:
    """诊断读出的分数另记。过门用的换问法前 10 仍是验收那一份。"""
    import chendong_n0_full_arch_train as train

    def protocol(*_args, **_kwargs):
        return {
            "exam_first": 0.2,
            "exam_second": 0.2,
            "retest_first": 0.2,
            "k_stops": [1],
            "stop_reasons": ["H1"],
            "stage2_write_log_entries": 0,
            "write_log_entries": 0,
            "consol_live_pass": False,
            "n_entries_used": 0,
            "total_kl": 0.0,
            "diag_exam_first_after_replay": 0.8,
            "arch_live": {"six_checks": {"all_six": True}},
        }

    saved = {"protocol": train._run_protocol, "joint": train._run_joint}
    train._run_protocol = protocol
    train._run_joint = lambda *_a, **_k: {"exam_first": 0.0, "exam_second": 0.0}
    try:
        out = train.run_stage1(0)
    finally:
        train._run_protocol = saved["protocol"]
        train._run_joint = saved["joint"]
    assert out["exam_first_full_arch"] == 0.2
    assert out["gate"]["exam_first_full_arch"] == 0.2
    assert out["consolidate"]["diag_exam_first_after_replay"] == 0.8


def test_hash_arm_uses_the_same_steps() -> None:
    """哈希对照用同一个种子、同一套前后 10 条。只换进网那一层。"""
    import chendong_n0_full_arch_train as train

    rows = train._facts()
    seen: list[tuple] = []

    def protocol(seed, _vocab, first, second, front):
        seen.append(
            (
                seed,
                front,
                [rec["teach"] for rec in first],
                [rec["teach"] for rec in second],
            )
        )
        return {
            "exam_first": 0.0,
            "exam_second": 0.0,
            "retest_first": 0.0,
            "k_stops": [1],
            "stop_reasons": ["H1"],
            "stage2_write_log_entries": 0,
            "write_log_entries": 0,
            "consol_live_pass": False,
            "n_entries_used": 0,
            "total_kl": 0.0,
            "diag_exam_first_after_replay": 0.0,
            "arch_live": {"six_checks": {"all_six": False}},
        }

    saved = {"protocol": train._run_protocol, "joint": train._run_joint}
    train._run_protocol = protocol
    train._run_joint = lambda *_a, **_k: {"exam_first": 0.0, "exam_second": 0.0}
    try:
        train.run_stage1(0)
    finally:
        train._run_protocol = saved["protocol"]
        train._run_joint = saved["joint"]
    teach_first = [rec["teach"] for rec in rows[:10]]
    teach_second = [rec["teach"] for rec in rows[10:]]
    assert seen == [
        (0, "char", teach_first, teach_second),
        (0, "hash", teach_first, teach_second),
    ]


def test_joint_reference_uses_the_same_twenty() -> None:
    """联合参照的哈希对照也用同一个种子、全部 20 条。先字表，再哈希。"""
    import chendong_n0_full_arch_train as train

    rows = train._facts()
    seen: list[tuple] = []

    def joint(seed, _vocab, got_rows, front):
        seen.append((seed, front, [rec["teach"] for rec in got_rows]))
        return {"exam_first": 0.0, "exam_second": 0.0}

    def protocol(*_args, **_kwargs):
        return {
            "exam_first": 0.0,
            "exam_second": 0.0,
            "retest_first": 0.0,
            "k_stops": [1],
            "stop_reasons": ["H1"],
            "stage2_write_log_entries": 0,
            "write_log_entries": 0,
            "consol_live_pass": False,
            "n_entries_used": 0,
            "total_kl": 0.0,
            "diag_exam_first_after_replay": 0.0,
            "arch_live": {"six_checks": {"all_six": False}},
        }

    saved = {"protocol": train._run_protocol, "joint": train._run_joint}
    train._run_protocol = protocol
    train._run_joint = joint
    try:
        train.run_stage1(0)
    finally:
        train._run_protocol = saved["protocol"]
        train._run_joint = saved["joint"]
    teach = [rec["teach"] for rec in rows]
    assert len(teach) == 20
    assert seen == [(0, "char", teach), (0, "hash", teach)]


def test_train_main_keeps_the_substrate_flag_false() -> None:
    """一次跑完写三个种子 0、1、2。基底标志保持假。不改现行结果文件。"""
    import json
    import tempfile
    from pathlib import Path

    import chendong_n0_full_arch_train as train

    live = train.OUTBOX / "n0-full-arch-train-latest.json"
    live_mtime = live.stat().st_mtime if live.is_file() else None

    def stage1(seed):
        return {
            "seed": seed,
            "arch_live": {"six_checks": {"all_six": False}},
            "gate": {
                "published": False,
                "line1_pass": None,
                "line2_pass": None,
                "line3_pass": None,
            },
        }

    saved = {"stage1": train.run_stage1, "outbox": train.OUTBOX}
    train.run_stage1 = stage1
    try:
        with tempfile.TemporaryDirectory() as tmp:
            train.OUTBOX = Path(tmp)
            code = train.main([])
            written = Path(tmp) / "n0-full-arch-train-latest.json"
            payload = json.loads(written.read_text(encoding="utf-8"))
    finally:
        train.run_stage1 = saved["stage1"]
        train.OUTBOX = saved["outbox"]
    assert code == 0
    assert payload["seeds"] == [0, 1, 2]
    assert [row["seed"] for row in payload["results"]] == [0, 1, 2]
    assert payload["has_neural_substrate"] is False
    assert payload["decides_complete_architecture"] is False
    assert payload["scores_are_a_pass"] is False
    if live_mtime is None:
        assert not live.is_file()
    else:
        assert live.stat().st_mtime == live_mtime


def main() -> int:
    test_prop_gate_blocks_are_counted_separately()
    test_six_checks_fail_when_surprise_does_not_fall()
    test_phase2_surprise_must_fall_when_it_is_recorded()
    test_fast_check_uses_surprise_not_abs_m()
    test_time_reversal_changes_scores_and_leaves_weights()
    test_board_and_block_rate_fail_on_the_stated_edges()
    test_outer_loop_check_needs_all_four()
    test_stop_surprise_is_one_minus_the_correct_probability()
    test_failed_self_check_withholds_exam_numbers()
    test_ties_fail_the_last_two_lines()
    test_three_seeds_all_required()
    test_exam_answer_is_the_stopped_step()
    test_reworded_exam_encodes_the_exam_sentence()
    test_joint_scores_stay_out_of_the_gate()
    test_diagnostic_readout_stays_out_of_the_gate()
    test_hash_arm_uses_the_same_steps()
    test_joint_reference_uses_the_same_twenty()
    test_train_main_keeps_the_substrate_flag_false()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
