"""睡眠回灌测试：只改B10、双轨记账、CONSOL-LIVE。"""
from __future__ import annotations

import sys

import torch

from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard, run_one_sample_tick_loop
from s5_arch_consolidate import (
    _b10_logits_for_r64,
    consolidate_sentence,
    consolidate_step,
    run_dual_track_consolidation,
)
from s5_b4_latency import make_b5_lif


def _build_write_log(seed: int, n_sentences: int = 5) -> list[dict]:
    torch.manual_seed(seed)
    b6 = B6FastLayer()
    b10 = B10Readout()
    write_log: list[dict] = []
    for i in range(n_sentences):
        bb = Blackboard()
        lif5 = make_b5_lif(beta=0.9)
        v = torch.randn(1, 64)
        v = v / v.norm()
        run_one_sample_tick_loop(
            v, b6, b10, bb, lif5, y=i % 20, t_steps=8, teach=True, write_log=write_log
        )
    return write_log, b10


def test_empty_write_log_is_skipped() -> None:
    b10 = B10Readout()
    result = consolidate_step(b10, [])
    assert result["skipped"] is True


def test_consolidate_changes_b10_weights() -> None:
    write_log, b10 = _build_write_log(seed=0)
    assert len(write_log) > 0, "本轮没写过黑板，无法测巩固——上游逻辑有问题"
    before = b10.fc.weight.clone()
    result = consolidate_step(b10, write_log)
    assert result["skipped"] is False
    assert result["n_entries"] <= 8
    assert not torch.allclose(b10.fc.weight, before), "巩固应该真改了 B10 读出突触"


def test_dual_track_gate_and_diag_differ() -> None:
    write_log, b10 = _build_write_log(seed=1)
    out = run_dual_track_consolidation(b10, write_log)
    assert out["consol_live_pass"] is True, "CONSOL-LIVE 未过：gate 轨与 diag 轨 B10 权重相同"


def test_identical_readout_copies_fail_the_check() -> None:
    """两份读出相同，读出对照这条不过。空日志不改权重。这条不过，六条就不过。"""
    from chendong_n0_full_arch_train import _six_checks

    b10 = B10Readout()
    before = {k: v.clone() for k, v in b10.state_dict().items()}
    out = run_dual_track_consolidation(b10, [])
    assert out["consolidation"]["skipped"] is True
    assert out["consol_live_pass"] is False
    for k, value in before.items():
        assert torch.equal(b10.state_dict()[k], value)
        assert torch.equal(out["gate_state"][k], out["diag_state"][k])

    failed = _six_checks(
        t_info=True,
        delta_wf=0.2,
        m_means=[0.9, 0.6],
        surprise_means=[0.5, 0.4],
        blocked=3,
        candidates=10,
        samples=4,
        samples_with_repl=1,
        max_active=8,
        slots_used=10,
        consol_differ=False,
        loop_a=True,
        loop_b=True,
        loop_c=True,
        loop_d=True,
    )
    assert failed["CONSOL-LIVE"] is False
    assert failed["all_six"] is False


def test_gate_track_matches_pre_consolidation() -> None:
    """gate 轨必须等于「巩固前」的权重，验收三数不能含回灌增益。"""
    write_log, b10 = _build_write_log(seed=2)
    before_state = {k: v.clone() for k, v in b10.state_dict().items()}
    out = run_dual_track_consolidation(b10, write_log)
    for k in before_state:
        assert torch.allclose(out["gate_state"][k], before_state[k]), f"gate 轨 {k} 不等于巩固前"


def test_readout_comparison_feeds_the_slot_straight_in() -> None:
    """读出对照把槽直接送进读出。8 拍看到的都是这条槽，不经过慢核。"""
    import s5_b4_latency as b4

    b10 = B10Readout()
    vec = torch.zeros(64)
    vec[3] = 1.0
    then = torch.zeros(1, 20)
    then[0, 4] = 8.0
    seen: list[torch.Tensor] = []
    real_step = b10.step

    def wrapped(r64, mem):
        seen.append(r64.detach().reshape(-1).clone())
        return real_step(r64, mem)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("读出对照不该走 B4")

    b10.step = wrapped
    real_enc = b4.latency_encode
    b4.latency_encode = forbidden
    w0 = b10.fc.weight.detach().clone()
    try:
        result = consolidate_step(
            b10,
            [{"vec64": vec.clone(), "score": 0.7, "logits_at_broadcast": then}],
        )
    finally:
        b4.latency_encode = real_enc
    assert result["skipped"] is False
    assert len(seen) == 8
    for item in seen:
        assert torch.equal(item, vec)
    assert not torch.equal(b10.fc.weight.detach(), w0)


def test_sleep_log_does_not_disturb_the_live_readout() -> None:
    """记睡眠日志时重跑读出，不能改掉这一拍活路径留下的膜电位、脉冲计数和快层突触。"""
    v = torch.randn(1, 64)
    v = v / v.norm()

    def once(log):
        torch.manual_seed(0)
        b6 = B6FastLayer()
        b10 = B10Readout()
        bb = Blackboard()
        out = run_one_sample_tick_loop(
            v, b6, b10, bb, make_b5_lif(beta=0.9), y=3, t_steps=8, teach=True, write_log=log
        )
        return out["acc10_logits"].detach(), b6.Wf.detach().clone(), b10.lif.mem.detach().clone()

    logits_off, wf_off, mem_off = once(None)
    logits_on, wf_on, mem_on = once([])
    assert torch.equal(logits_on, logits_off)
    assert torch.equal(wf_on, wf_off)
    assert torch.equal(mem_on, mem_off)


def test_forward_ignores_entries_already_in_the_log() -> None:
    """前向不读日志。里面先放一条垃圾，20 类分数仍和空日志一样。新记下的接在后面。"""
    v = torch.randn(1, 64)
    v = v / v.norm()

    def once(log):
        torch.manual_seed(0)
        b6 = B6FastLayer()
        b10 = B10Readout()
        bb = Blackboard()
        out = run_one_sample_tick_loop(
            v, b6, b10, bb, make_b5_lif(beta=0.9), y=3, t_steps=8, teach=True, write_log=log
        )
        return out["acc10_logits"].detach()

    empty: list[dict] = []
    garbage: list[dict] = [
        {
            "vec64": torch.ones(64),
            "score": 99.0,
            "logits_at_broadcast": torch.full((1, 20), 7.0),
        }
    ]
    assert torch.equal(once(garbage), once(empty))
    assert garbage[0]["score"] == 99.0
    assert len(garbage) > 1


def test_slot_that_goes_dark_this_tick_stays_out_of_the_log() -> None:
    """同一拍已经空掉的槽不进日志。分乘 0.9 后低于 0.05 的那条没有记录。仍亮的那条分数是 0.9。"""
    import s5_arch_blackboard as bbmod

    real = bbmod._build_candidates
    calls = {"n": 0}

    def once(acc1, acc_f, c3):
        calls["n"] += 1
        if calls["n"] != 1:
            return {}
        dark = torch.zeros(64)
        dark[0] = 1.0
        lit = torch.zeros(64)
        lit[1] = 1.0
        return {"dark": (0.05, dark), "lit": (1.0, lit)}

    bbmod._build_candidates = once
    try:
        log: list[dict] = []
        run_one_sample_tick_loop(
            torch.zeros(1, 64),
            B6FastLayer(),
            B10Readout(),
            Blackboard(),
            make_b5_lif(beta=0.9),
            y=None,
            t_steps=8,
            teach=False,
            write_log=log,
        )
    finally:
        bbmod._build_candidates = real
    assert len(log) == 1
    assert float(log[0]["vec64"][0]) == 0.0
    assert float(log[0]["vec64"][1]) == 1.0
    assert abs(log[0]["score"] - 0.9) < 1e-6


def test_logged_target_is_that_slots_own_readout() -> None:
    """睡眠日志里的目标，是这条槽自己走读出得到的脉冲计数。巩固不改快层突触。"""
    torch.manual_seed(4)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = make_b5_lif(beta=0.9)
    write_log: list[dict] = []
    v = torch.randn(1, 64)
    v = v / v.norm()
    run_one_sample_tick_loop(
        v, b6, b10, bb, lif5, y=0, t_steps=8, teach=True, write_log=write_log
    )
    assert write_log, "这条样本没有写入黑板"
    wf = b6.Wf.clone()
    for entry in write_log:
        got = _b10_logits_for_r64(b10, entry["vec64"])
        assert torch.allclose(got, entry["logits_at_broadcast"]), "目标不是这条槽自己的读出"
    consolidate_step(b10, write_log)
    assert torch.equal(b6.Wf, wf)


def _kl(left: torch.Tensor, right: torch.Tensor) -> float:
    """KL(left ‖ right)，left/right 都是 logits。"""
    p = torch.softmax(left, dim=-1)
    log_p = torch.log_softmax(left, dim=-1)
    log_q = torch.log_softmax(right, dim=-1)
    return float((p * (log_p - log_q)).sum())


def test_consolidation_loss_is_current_against_then() -> None:
    """设计写 KL(当前 ‖ 当时)。反向的 KL(当时 ‖ 当前) 不是这一步的损失。"""
    torch.manual_seed(5)
    b10 = B10Readout()
    vec = torch.randn(64)
    vec = vec / vec.norm()
    with torch.no_grad():
        current = _b10_logits_for_r64(b10, vec).detach()
    then = current.clone()
    then[..., 0] = then[..., 0] + 3.0
    forward = _kl(current, then)
    backward = _kl(then, current)
    assert abs(forward - backward) > 1e-3
    result = consolidate_step(
        b10,
        [{"vec64": vec, "score": 1.0, "logits_at_broadcast": then}],
    )
    assert abs(result["total_kl"] - forward) < 1e-4, result["total_kl"]
    assert abs(result["total_kl"] - backward) > 1e-3


def test_sleep_updates_rows_that_teaching_has_frozen() -> None:
    """阶段二冻结只约束教后 10 条。回灌改整份读出，做完冻结钩子还在。"""
    torch.manual_seed(0)
    b10 = B10Readout()
    b10.freeze_fc_rows(range(0, 10))
    vec = torch.randn(64)
    vec = vec / vec.norm()
    then = torch.zeros(1, 20)
    then[0, 0] = 6.0
    before = b10.fc.weight.detach().clone()
    consolidate_step(b10, [{"vec64": vec, "score": 1.0, "logits_at_broadcast": then}])
    assert float((b10.fc.weight.detach() - before)[0].abs().sum()) > 0
    assert list(b10._frozen_rows) == list(range(10))
    b10.zero_grad(set_to_none=True)
    logits = _b10_logits_for_r64(b10, vec)
    torch.nn.functional.cross_entropy(logits, torch.tensor([3])).backward()
    assert float(b10.fc.weight.grad[:10].abs().sum()) == 0.0
    assert float(b10.fc.weight.grad[10:].abs().sum()) > 0.0


def test_top_k_capped_at_eight() -> None:
    write_log, b10 = _build_write_log(seed=3, n_sentences=8)  # 多句子，写日志会超过8条
    result = consolidate_step(b10, write_log)
    assert result["n_entries"] <= 8


def test_readout_comparison_keeps_the_eight_highest_scores() -> None:
    """读出对照按槽分取最高的 8 条。日志里排在前面的低分不算。"""
    import s5_arch_consolidate as sc

    b10 = B10Readout()
    log = []
    low = torch.zeros(64)
    low[0] = 1.0
    log.append({"vec64": low, "score": 0.01, "logits_at_broadcast": torch.zeros(1, 20)})
    highs = []
    for i in range(8):
        vec = torch.zeros(64)
        vec[i + 1] = 1.0
        highs.append(vec)
        log.append({
            "vec64": vec,
            "score": 0.9 - 0.05 * i,
            "logits_at_broadcast": torch.zeros(1, 20),
        })
    seen: list[torch.Tensor] = []
    real = sc._b10_logits_for_r64

    def wrapped(b10_arg, r64, t_steps=8):
        seen.append(r64.detach().reshape(-1).clone())
        return real(b10_arg, r64, t_steps)

    sc._b10_logits_for_r64 = wrapped
    try:
        result = sc.consolidate_step(b10, log)
    finally:
        sc._b10_logits_for_r64 = real
    assert result["n_entries"] == 8
    assert len(seen) == 8
    assert not any(torch.allclose(got, low) for got in seen)
    assert any(torch.allclose(got, highs[0]) for got in seen)


def test_sleep_log_has_no_sentence_or_label() -> None:
    """日志只有槽的前 64 维、当时的分、这条槽自己的 20 维读出。没有原句，没有标签。

    这一步的 Adam 学习率是 0.0001，只建一次。
    """
    torch.manual_seed(6)
    b6 = B6FastLayer()
    b10 = B10Readout()
    write_log: list[dict] = []
    v = torch.randn(1, 64)
    v = v / v.norm()
    run_one_sample_tick_loop(
        v, b6, b10, Blackboard(), make_b5_lif(beta=0.9),
        y=4, t_steps=8, teach=True, write_log=write_log,
    )
    assert write_log, "这条样本没有写入黑板"
    for entry in write_log:
        assert set(entry) == {"vec64", "score", "logits_at_broadcast"}
        assert tuple(entry["vec64"].shape) == (64,)
        assert entry["logits_at_broadcast"].shape[-1] == 20
        assert isinstance(entry["score"], float)

    import s5_arch_consolidate as sc

    seen: list[float] = []
    real = torch.optim.Adam

    def wrapped(params, lr=1e-3, **kwargs):
        seen.append(float(lr))
        return real(params, lr=lr, **kwargs)

    sc.torch.optim.Adam = wrapped
    try:
        consolidate_step(b10, write_log)
    finally:
        sc.torch.optim.Adam = real
    assert seen == [1e-4]


def test_consolidation_steps_adam_once_for_the_chosen_slots() -> None:
    """选中的槽一起走一步。两条日志，Adam 只走一步。"""
    import s5_arch_consolidate as sc

    b10 = B10Readout()
    first = torch.zeros(64)
    first[0] = 1.0
    second = torch.zeros(64)
    second[1] = 1.0
    then = torch.zeros(1, 20)
    then[0, 0] = 2.0
    log = [
        {"vec64": first, "score": 0.4, "logits_at_broadcast": then},
        {"vec64": second, "score": 0.8, "logits_at_broadcast": then.clone()},
    ]
    steps = {"n": 0}
    real = torch.optim.Adam

    def wrapped(params, lr=1e-3, **kwargs):
        opt = real(params, lr=lr, **kwargs)
        real_step = opt.step

        def counting(*args, **kw):
            steps["n"] += 1
            return real_step(*args, **kw)

        opt.step = counting
        return opt

    sc.torch.optim.Adam = wrapped
    try:
        result = consolidate_step(b10, log)
    finally:
        sc.torch.optim.Adam = real
    assert result["n_entries"] == 2
    assert steps["n"] == 1


def test_kept_consolidation_changes_readout_and_leaves_it() -> None:
    """整理走慢核 8 拍，只改读出，改动留下。快层和没亮的槽不动。"""
    import s5_arch_consolidate as sc
    import s5_b4_latency as b4

    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    vec = torch.randn(64)
    vec = vec / vec.norm()
    other = torch.randn(64)
    bb.slot_active[0] = True
    bb.slot_score[0] = 0.8
    bb.slot_vec[0, :64] = vec
    bb.slot_active[1] = False
    bb.slot_vec[1, :64] = other
    then = torch.zeros(1, 20)
    then[0, 3] = 8.0
    write_log = [
        {"vec64": vec.clone(), "score": 0.8, "logits_at_broadcast": then.clone()},
        {"vec64": other.clone(), "score": 0.9, "logits_at_broadcast": torch.zeros(1, 20)},
    ]
    wf0 = b6.Wf.detach().clone()
    e0 = b6.e.detach().clone()
    w0 = b10.fc.weight.detach().clone()
    b0 = b10.fc.bias.detach().clone()
    encodes = {"n": 0}
    steps = {"n": 0}
    real_enc = b4.latency_encode
    real_adam = torch.optim.Adam

    def wrapped_enc(v64, t_steps, g=1.0):
        encodes["n"] += 1
        return real_enc(v64, t_steps, g)

    def wrapped_adam(params, lr=1e-3, **kwargs):
        steps["n"] += 1
        assert float(lr) == 1e-4
        opt = real_adam(params, lr=lr, **kwargs)
        real_step = opt.step

        def counting_step(*args, **kw):
            steps["n"] += 1
            return real_step(*args, **kw)

        opt.step = counting_step
        return opt

    b4.latency_encode = wrapped_enc
    sc.torch.optim.Adam = wrapped_adam
    try:
        result = sc.consolidate_kept(
            b6, b10, bb, write_log, lambda: make_b5_lif(beta=0.9)
        )
    finally:
        b4.latency_encode = real_enc
        sc.torch.optim.Adam = real_adam
    assert result["skipped"] is False
    assert result["n_entries"] == 1
    assert result["kept"] is True
    assert encodes["n"] == 1
    assert steps["n"] == 2
    assert not torch.equal(b10.fc.weight.detach(), w0) or not torch.equal(b10.fc.bias.detach(), b0)
    assert torch.equal(b6.Wf.detach(), wf0)
    assert torch.equal(b6.e.detach(), e0)
    after = b10.fc.weight.detach().clone()
    again = sc.consolidate_kept(b6, b10, bb, [], lambda: make_b5_lif(beta=0.9))
    assert again["skipped"] is True
    assert torch.equal(b10.fc.weight.detach(), after)


def test_consolidation_reencodes_the_slot_for_eight_ticks() -> None:
    """整理把这条槽从 B4 重编码，走 8 拍。不是把槽直接送进读出。"""
    import s5_arch_consolidate as sc
    import s5_b4_latency as b4

    b6 = B6FastLayer()
    b10 = B10Readout()
    board = Blackboard()
    vec = torch.zeros(64)
    vec[5] = 1.0
    board.slot_active[0] = True
    board.slot_score[0] = 0.6
    board.slot_vec[0, :64] = vec
    then = torch.zeros(1, 20)
    then[0, 2] = 4.0
    seen: list[tuple[torch.Tensor, int]] = []
    real_enc = b4.latency_encode

    def wrapped_enc(v64, t_steps, g=1.0):
        seen.append((v64.detach().clone(), int(t_steps)))
        spikes = real_enc(v64, t_steps, g)
        assert spikes.shape[0] == 8
        return spikes

    b4.latency_encode = wrapped_enc
    try:
        result = sc.consolidate_kept(
            b6,
            b10,
            board,
            [{"vec64": vec.clone(), "score": 0.6, "logits_at_broadcast": then}],
            lambda: make_b5_lif(beta=0.9),
        )
    finally:
        b4.latency_encode = real_enc
    assert result["skipped"] is False
    assert len(seen) == 1
    got, ticks = seen[0]
    assert ticks == 8
    assert torch.allclose(got.reshape(-1), vec)


def test_lit_slot_without_a_logged_readout_is_not_consolidated() -> None:
    """仍亮、但日志里没有当时读出的槽，不参与整理。对得上的那条才走。"""
    import s5_arch_blackboard as bbmod
    import s5_arch_consolidate as sc

    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    matched = torch.zeros(64)
    matched[0] = 1.0
    stranger = torch.zeros(64)
    stranger[1] = 1.0
    bb.slot_active[0] = True
    bb.slot_score[0] = 0.2
    bb.slot_vec[0, :64] = matched
    bb.slot_active[1] = True
    bb.slot_score[1] = 0.9
    bb.slot_vec[1, :64] = stranger
    then = torch.zeros(1, 20)
    then[0, 2] = 4.0
    log = [{"vec64": matched.clone(), "score": 0.2, "logits_at_broadcast": then}]
    seen: list[torch.Tensor] = []
    real = bbmod.run_one_sample_tick_loop

    def wrapped(v64, b6_arg, b10_arg, *args, **kwargs):
        seen.append(v64.detach().reshape(-1).clone())
        return {"acc10_logits": b10_arg.fc(v64.reshape(1, -1))}

    w0 = b10.fc.weight.detach().clone()
    bbmod.run_one_sample_tick_loop = wrapped
    try:
        result = sc.consolidate_kept(b6, b10, bb, log, lambda: make_b5_lif(beta=0.9))
    finally:
        bbmod.run_one_sample_tick_loop = real
    assert result["skipped"] is False
    assert result["n_entries"] == 1
    assert len(seen) == 1
    assert torch.allclose(seen[0], matched)
    assert not torch.equal(b10.fc.weight.detach(), w0)

    only = Blackboard()
    only.slot_active[0] = True
    only.slot_score[0] = 0.9
    only.slot_vec[0, :64] = stranger
    w1 = b10.fc.weight.detach().clone()
    alone = sc.consolidate_kept(b6, b10, only, log, lambda: make_b5_lif(beta=0.9))
    assert alone["skipped"] is True
    assert torch.equal(b10.fc.weight.detach(), w1)


def test_later_log_of_the_same_slot_is_the_target() -> None:
    """同一条槽记了两次，用后一次的读出。后一条若是别的槽，不盖掉这一条。"""
    from s5_arch_consolidate import _logged_logits

    vec = torch.zeros(64)
    vec[0] = 1.0
    other = torch.zeros(64)
    other[1] = 1.0
    early = torch.zeros(1, 20)
    early[0, 1] = 3.0
    late = torch.zeros(1, 20)
    late[0, 4] = 5.0
    same = [
        {"vec64": vec.clone(), "score": 0.2, "logits_at_broadcast": early},
        {"vec64": vec.clone(), "score": 0.4, "logits_at_broadcast": late},
    ]
    assert torch.equal(_logged_logits(vec, same), late)
    different = [
        {"vec64": vec.clone(), "score": 0.2, "logits_at_broadcast": early},
        {"vec64": other.clone(), "score": 0.9, "logits_at_broadcast": late},
    ]
    assert torch.equal(_logged_logits(vec, different), early)
    assert _logged_logits(other, same) is None


def test_consolidation_keeps_only_the_eight_highest_slots() -> None:
    """亮着的槽多于 8 条时，只整理槽分最高的 8 条。"""
    import s5_arch_blackboard as bbmod
    from s5_arch_consolidate import consolidate_kept

    seen: list[torch.Tensor] = []
    real = bbmod.run_one_sample_tick_loop

    def wrapped(v64, b6, b10, *args, **kwargs):
        seen.append(v64.detach().reshape(-1).clone())
        return {"acc10_logits": b10.fc(v64.reshape(1, -1))}

    bbmod.run_one_sample_tick_loop = wrapped
    try:
        board = Blackboard()
        log: list[dict] = []
        for i in range(9):
            vec = torch.zeros(64)
            vec[i] = 1.0
            board.slot_active[i] = True
            board.slot_score[i] = 0.1 * (i + 1)
            board.slot_vec[i, :64] = vec
            log.append(
                {
                    "vec64": vec.clone(),
                    "score": float(board.slot_score[i]),
                    "logits_at_broadcast": torch.zeros(1, 20),
                }
            )
        result = consolidate_kept(
            B6FastLayer(), B10Readout(), board, log, lambda: None
        )
    finally:
        bbmod.run_one_sample_tick_loop = real
    lowest = torch.zeros(64)
    lowest[0] = 1.0
    assert result["n_entries"] == 8
    assert len(seen) == 8
    assert not any(torch.allclose(got, lowest) for got in seen)


def test_one_real_sentence_consolidates_the_lit_slots() -> None:
    """真实一句停下来后，仍亮的槽会被整理，读出改动留下。字突触和快层不在这一步里动。"""
    from chendong_exam_facts import _facts
    from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    rec = rows[0]
    vocab = build_vocab([rec["teach"]])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    b6, b10 = B6FastLayer(), B10Readout()
    b14, b15 = B14Proposition(), B15OuterLoop()
    opt = torch.optim.Adam(
        list(stage1.syn.parameters())
        + list(b10.parameters())
        + list(b14.parameters())
        + list(b15.Wh.parameters()),
        lr=0.003,
        weight_decay=0.0,
    )
    bb = Blackboard()
    log: list[dict] = []
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
        y=int(rec["label"]), teach=True, k_loop=6,
        train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
        write_log=log, wh_cap_supervise=True,
    )
    assert all(set(entry) == {"vec64", "score", "logits_at_broadcast"} for entry in log)
    syn0 = stage1.syn.weight.detach().clone()
    wf0 = b6.Wf.detach().clone()
    w0 = b10.fc.weight.detach().clone()
    result = consolidate_sentence(b6, b10, bb, log)
    assert result["skipped"] is False
    assert result["n_entries"] == 8
    assert int(bb.slot_active.sum()) == 8
    assert not torch.equal(b10.fc.weight.detach(), w0)
    assert torch.equal(stage1.syn.weight.detach(), syn0)
    assert torch.equal(b6.Wf.detach(), wf0)


def test_stage_end_restore_does_not_wipe_sentence_consolidation() -> None:
    """一句结束后的整理留下。阶段末读出对照改回去，回到的是整理之后的读出。"""
    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    vec = torch.randn(64)
    vec = vec / vec.norm()
    bb.slot_active[0] = True
    bb.slot_score[0] = 0.8
    bb.slot_vec[0, :64] = vec
    then = torch.zeros(1, 20)
    then[0, 3] = 8.0
    sentence_log = [{"vec64": vec.clone(), "score": 0.8, "logits_at_broadcast": then.clone()}]
    before = b10.fc.weight.detach().clone()
    consolidate_sentence(b6, b10, bb, sentence_log)
    kept = b10.fc.weight.detach().clone()
    assert not torch.equal(kept, before)
    consol = run_dual_track_consolidation(b10, sentence_log)
    b10.load_state_dict(consol["gate_state"])
    assert torch.equal(b10.fc.weight.detach(), kept)


def test_consolidation_updates_frozen_readout_rows_then_freezes_again() -> None:
    """阶段二的行冻结只约束交叉熵。整理先摘掉，旧行也能改，做完再冻上。"""
    import s5_arch_blackboard as bbmod
    from s5_arch_consolidate import consolidate_kept

    real_tick = bbmod.run_one_sample_tick_loop

    def tick(v64, b6, b10, *args, **kwargs):
        return {"acc10_logits": b10.fc(v64.reshape(1, -1))}

    bbmod.run_one_sample_tick_loop = tick
    try:
        b10 = B10Readout()
        b10.freeze_fc_rows(range(10))
        board = Blackboard()
        vec = torch.zeros(64)
        vec[0] = 1.0
        board.slot_active[0] = True
        board.slot_score[0] = 0.9
        board.slot_vec[0, :64] = vec
        then = torch.zeros(1, 20)
        then[0, 0] = 8.0
        row0 = b10.fc.weight.detach()[0].clone()
        consolidate_kept(
            B6FastLayer(),
            b10,
            board,
            [{"vec64": vec.clone(), "score": 0.9, "logits_at_broadcast": then}],
            lambda: None,
        )
        assert not torch.equal(b10.fc.weight.detach()[0], row0)
        assert list(b10._frozen_rows) == list(range(10))
        b10.zero_grad()
        (b10.fc.weight.sum() + b10.fc.bias.sum()).backward()
        assert float(b10.fc.weight.grad[0].abs().sum()) == 0.0
        assert float(b10.fc.weight.grad[10].abs().sum()) > 0.0
    finally:
        bbmod.run_one_sample_tick_loop = real_tick


def test_many_slots_take_one_step_and_skip_the_outer_loop() -> None:
    """多条槽加在同一次更新里，只走一步。这一步不进外层循环。"""
    import s5_arch_blackboard as bbmod
    import s5_arch_consolidate as sc
    import s5_arch_outer_loop as ol
    from s5_arch_consolidate import consolidate_kept

    steps = {"n": 0}
    outer_calls = {"n": 0}
    real_tick = bbmod.run_one_sample_tick_loop
    real_outer = ol.run_outer_loop
    real_adam = torch.optim.Adam

    def tick(v64, b6, b10, *args, **kwargs):
        return {"acc10_logits": b10.fc(v64.reshape(1, -1))}

    def outer(*args, **kwargs):
        outer_calls["n"] += 1
        return real_outer(*args, **kwargs)

    def adam(params, lr=1e-3, **kwargs):
        assert float(lr) == 1e-4
        opt = real_adam(params, lr=lr, **kwargs)
        real_step = opt.step

        def counting(*args, **kw):
            steps["n"] += 1
            return real_step(*args, **kw)

        opt.step = counting
        return opt

    bbmod.run_one_sample_tick_loop = tick
    ol.run_outer_loop = outer
    sc.torch.optim.Adam = adam
    try:
        board = Blackboard()
        log: list[dict] = []
        for i in range(2):
            vec = torch.zeros(64)
            vec[i] = 1.0
            board.slot_active[i] = True
            board.slot_score[i] = 0.4 + i
            board.slot_vec[i, :64] = vec
            log.append(
                {
                    "vec64": vec.clone(),
                    "score": float(board.slot_score[i]),
                    "logits_at_broadcast": torch.zeros(1, 20),
                }
            )
        result = consolidate_kept(B6FastLayer(), B10Readout(), board, log, lambda: None)
    finally:
        bbmod.run_one_sample_tick_loop = real_tick
        ol.run_outer_loop = real_outer
        sc.torch.optim.Adam = real_adam
    assert result["n_entries"] == 2
    assert steps["n"] == 1
    assert outer_calls["n"] == 0


def test_next_sentence_starts_from_the_kept_readout() -> None:
    """第一句整理留下的读出，就是第二句开始时的读出。中间不改回去。"""
    from chendong_exam_facts import _facts
    from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()[:2]
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    b6, b10 = B6FastLayer(), B10Readout()
    b14, b15 = B14Proposition(), B15OuterLoop()
    opt = torch.optim.Adam(
        list(stage1.syn.parameters())
        + list(b10.parameters())
        + list(b14.parameters())
        + list(b15.Wh.parameters()),
        lr=0.003,
        weight_decay=0.0,
    )
    log: list[dict] = []
    before = b10.fc.weight.detach().clone()
    after_first = None
    at_second_start = None
    for i, rec in enumerate(rows):
        if i == 1:
            at_second_start = b10.fc.weight.detach().clone()
        bb = Blackboard()
        n_log = len(log)
        v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
        run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=int(rec["label"]), teach=True, k_loop=6,
            train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
            write_log=log, wh_cap_supervise=True,
        )
        mid = b10.fc.weight.detach().clone()
        consolidate_sentence(b6, b10, bb, log[n_log:])
        if i == 0:
            after_first = b10.fc.weight.detach().clone()
            assert not torch.equal(after_first, mid)
    assert after_first is not None and at_second_start is not None
    assert torch.equal(at_second_start, after_first)
    assert not torch.equal(after_first, before)


def test_exam_does_not_run_consolidation() -> None:
    """考试只用已经留下的读出，不再跑整理。"""
    import chendong_n0_full_arch_train as tr
    from chendong_exam_facts import _facts
    from s5_arch_outer_loop import B14Proposition, B15OuterLoop
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    calls = {"n": 0}
    real = tr.consolidate_sentence

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    tr.consolidate_sentence = wrapped
    try:
        rows = _facts()
        rec = rows[0]
        vocab = build_vocab([rec["teach"]])
        torch.manual_seed(0)
        stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
        b6, b10 = B6FastLayer(), B10Readout()
        b14, b15 = B14Proposition(), B15OuterLoop()
        w0 = b10.fc.weight.detach().clone()
        tr._acc_full_arch(stage1, b6, b10, b14, b15, [rec], "exam")
    finally:
        tr.consolidate_sentence = real
    assert calls["n"] == 0
    assert torch.equal(b10.fc.weight.detach(), w0)


def test_each_sentence_consolidates_only_its_own_new_log() -> None:
    """每一句结束只整理这一句新写下的日志。第二句带去的是 1 条，不是两句加起来的 2 条。"""
    import chendong_n0_full_arch_train as tr
    from s5_vocab import UNK, Vocab

    vocab = Vocab(
        char_to_id={UNK: 0, "水": 1, "火": 2},
        df={"水": 1, "火": 1},
        n_sentences=2,
        built_at="t",
    )
    rows = [
        {"teach": "水", "exam": "水", "answer": "水", "label": 0},
        {"teach": "火", "exam": "火", "answer": "火", "label": 1},
    ]
    seen: list[int] = []
    real_epochs = tr.EPOCHS
    real_outer = tr.run_outer_loop
    real_consol = tr.consolidate_sentence
    real_acc = tr._acc_full_arch

    def outer(*_args, write_log=None, **_kwargs):
        if write_log is not None:
            write_log.append({"n": len(write_log)})

    def consol(*args, **_kwargs):
        seen.append(len(args[3]))

    tr.EPOCHS = 1
    tr.run_outer_loop = outer
    tr.consolidate_sentence = consol
    tr._acc_full_arch = lambda *_a, **_k: 0.0
    try:
        tr._run_joint(0, vocab, rows, "char")
    finally:
        tr.EPOCHS = real_epochs
        tr.run_outer_loop = real_outer
        tr.consolidate_sentence = real_consol
        tr._acc_full_arch = real_acc
    assert seen == [1, 1]


def test_phase_two_consolidates_only_the_second_ten_log() -> None:
    """后 10 条也是一句一条。第二阶段带去的日志里没有前 10 条写下的记录。"""
    import chendong_n0_full_arch_train as tr
    from s5_vocab import UNK, Vocab

    vocab = Vocab(
        char_to_id={UNK: 0, "水": 1, "火": 2},
        df={"水": 1, "火": 1},
        n_sentences=2,
        built_at="t",
    )
    first = [
        {"teach": "水", "exam": "水", "answer": "水", "label": 0},
        {"teach": "水", "exam": "水", "answer": "水", "label": 0},
    ]
    second = [
        {"teach": "火", "exam": "火", "answer": "火", "label": 1},
        {"teach": "火", "exam": "火", "answer": "火", "label": 1},
    ]
    seq = {"n": 0}
    seen: list[list[int]] = []
    saved = {
        "epochs": tr.EPOCHS,
        "outer": tr.run_outer_loop,
        "consol": tr.consolidate_sentence,
        "acc": tr._acc_full_arch,
        "dual": tr.run_dual_track_consolidation,
        "bce": tr.wh_cap_bce,
        "tinfo": tr._t_info_score_changes,
    }

    def outer(*_args, write_log=None, **_kwargs):
        if write_log is not None:
            seq["n"] += 1
            write_log.append({"i": seq["n"]})
        return {
            "k_stop": 1,
            "stop_reason": "H1",
            "n_propositions": 0,
            "halt_history": [],
            "per_step": [],
            "final_logits": torch.zeros(1, 20, requires_grad=True),
            "m_abs_sum": 0.0,
            "m_n": 1,
            "answer_target_p": 1.0,
            "answer_loss": torch.zeros((), requires_grad=True),
        }

    def consol(*args, **_kwargs):
        seen.append([entry["i"] for entry in args[3]])

    def dual(b10, _log):
        state = {key: value.detach().clone() for key, value in b10.state_dict().items()}
        return {
            "consolidation": {"n_entries": 0, "total_kl": 0.0},
            "gate_state": state,
            "diag_state": state,
            "consol_live_pass": False,
        }

    tr.EPOCHS = 1
    tr.run_outer_loop = outer
    tr.consolidate_sentence = consol
    tr._acc_full_arch = lambda *_a, **_k: 0.0
    tr.run_dual_track_consolidation = dual
    tr.wh_cap_bce = lambda *_a, **_k: None
    tr._t_info_score_changes = lambda *_a, **_k: True
    try:
        tr._run_protocol(0, vocab, first, second, "char")
    finally:
        tr.EPOCHS = saved["epochs"]
        tr.run_outer_loop = saved["outer"]
        tr.consolidate_sentence = saved["consol"]
        tr._acc_full_arch = saved["acc"]
        tr.run_dual_track_consolidation = saved["dual"]
        tr.wh_cap_bce = saved["bce"]
        tr._t_info_score_changes = saved["tinfo"]
    assert seen == [[1], [2], [3], [4]]


def test_each_sentence_is_swept_eight_times() -> None:
    """前 10 条和后 10 条都是每条扫 8 遍。Fisher 那一次不开教学，不占这 8 遍。"""
    import chendong_n0_full_arch_train as tr
    from s5_vocab import UNK, Vocab

    assert tr.EPOCHS == 8
    vocab = Vocab(
        char_to_id={UNK: 0, "水": 1},
        df={"水": 1},
        n_sentences=1,
        built_at="t",
    )
    first = [{"teach": "水", "exam": "水", "answer": "水", "label": 0}]
    second = [{"teach": "水", "exam": "水", "answer": "水", "label": 1}]
    flags: list[bool] = []
    saved = {
        "outer": tr.run_outer_loop,
        "acc": tr._acc_full_arch,
        "bce": tr.wh_cap_bce,
    }

    def outer(*_args, **kwargs):
        flags.append(bool(kwargs.get("teach")))
        return {
            "k_stop": 1,
            "stop_reason": "H1",
            "n_propositions": 0,
            "halt_history": [],
            "per_step": [],
            "final_logits": torch.zeros(1, 20, requires_grad=True),
            "m_abs_sum": 0.0,
            "m_n": 1,
            "answer_target_p": 1.0,
            "answer_loss": torch.zeros((), requires_grad=True),
        }

    tr.run_outer_loop = outer
    tr._acc_full_arch = lambda *_a, **_k: 0.0
    tr.wh_cap_bce = lambda *_a, **_k: None
    try:
        tr._run_protocol(0, vocab, first, second, "char")
    finally:
        tr.run_outer_loop = saved["outer"]
        tr._acc_full_arch = saved["acc"]
        tr.wh_cap_bce = saved["bce"]
    assert flags == [True] * 8 + [False] + [True] * 8


def test_consolidation_keeps_the_fast_eligibility_trace() -> None:
    """整理不改快层资格迹。先填上非零值，走完仍是这份。"""
    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    b6.e.fill_(0.3)
    board = Blackboard()
    vec = torch.randn(64)
    vec = vec / vec.norm()
    board.slot_active[0] = True
    board.slot_score[0] = 0.8
    board.slot_vec[0, :64] = vec
    then = torch.zeros(1, 20)
    then[0, 1] = 4.0
    log = [{"vec64": vec.clone(), "score": 0.8, "logits_at_broadcast": then}]
    before = b6.e.detach().clone()
    consolidate_sentence(b6, b10, board, log)
    assert torch.equal(b6.e.detach(), before)
    assert float(before.abs().sum()) > 0


def test_consolidation_does_not_write_the_main_adam() -> None:
    """整理另开 Adam，学习率 0.0001。主 Adam 的动量和步数不动。读出权重要动。"""
    import copy

    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    opt = torch.optim.Adam(b10.parameters(), lr=3e-3, weight_decay=0.0)
    (b10.fc.weight.sum() + b10.fc.bias.sum()).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    before = copy.deepcopy(opt.state_dict())
    assert any(
        float(slot["exp_avg"].abs().sum()) > 0.0
        for slot in before["state"].values()
        if "exp_avg" in slot
    )
    board = Blackboard()
    vec = torch.randn(64)
    vec = vec / vec.norm()
    board.slot_active[0] = True
    board.slot_score[0] = 0.8
    board.slot_vec[0, :64] = vec
    then = torch.zeros(1, 20)
    then[0, 1] = 4.0
    log = [{"vec64": vec.clone(), "score": 0.8, "logits_at_broadcast": then}]
    read_before = b10.fc.weight.detach().clone()
    result = consolidate_sentence(b6, b10, board, log)
    after = opt.state_dict()
    assert result["skipped"] is False
    assert not torch.equal(b10.fc.weight.detach(), read_before)
    assert before["param_groups"] == after["param_groups"]
    assert set(before["state"]) == set(after["state"])
    for key, slot in before["state"].items():
        for name, value in slot.items():
            got = after["state"][key][name]
            if torch.is_tensor(value):
                assert torch.equal(value, got)
            else:
                assert value == got


def test_consolidation_leaves_the_fast_weight() -> None:
    """整理不改快层突触。先填上非零的 Wf，走完仍是这份。读出这一步要动。"""
    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    with torch.no_grad():
        b6.Wf.fill_(0.4)
    board = Blackboard()
    vec = torch.randn(64)
    vec = vec / vec.norm()
    board.slot_active[0] = True
    board.slot_score[0] = 0.8
    board.slot_vec[0, :64] = vec
    then = torch.zeros(1, 20)
    then[0, 1] = 4.0
    log = [{"vec64": vec.clone(), "score": 0.8, "logits_at_broadcast": then}]
    wf_before = b6.Wf.detach().clone()
    read_before = b10.fc.weight.detach().clone()
    result = consolidate_sentence(b6, b10, board, log)
    assert result["skipped"] is False
    assert torch.equal(b6.Wf.detach(), wf_before)
    assert float(wf_before.abs().sum()) > 0
    assert not torch.equal(b10.fc.weight.detach(), read_before)


def test_consolidation_leaves_character_table_and_gates() -> None:
    """整理不查字突触表，也不改 Wp、Wg、Wh。读出这一步要动，才算真的跑过。"""
    from chendong_exam_facts import _facts
    from s5_arch_outer_loop import B14Proposition, B15OuterLoop
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    b6, b10 = B6FastLayer(), B10Readout()
    b14, b15 = B14Proposition(), B15OuterLoop()
    with torch.no_grad():
        syn = stage1.syn.weight
        syn.copy_(torch.arange(syn.numel(), dtype=torch.float32).reshape_as(syn) * 0.001)
        b14.Wp.weight.add_(0.25)
        b15.Wg.weight.fill_(0.2)
        b15.Wh.weight.fill_(0.3)
        b15.Wh.bias.fill_(0.4)
        b15.e_g.fill_(0.5)
    board = Blackboard()
    vec = torch.randn(64)
    vec = vec / vec.norm()
    board.slot_active[0] = True
    board.slot_score[0] = 0.8
    board.slot_vec[0, :64] = vec
    then = torch.zeros(1, 20)
    then[0, 2] = 6.0
    log = [{"vec64": vec.clone(), "score": 0.8, "logits_at_broadcast": then}]
    before = {
        "syn": stage1.syn.weight.detach().clone(),
        "wp": b14.Wp.weight.detach().clone(),
        "wg": b15.Wg.weight.detach().clone(),
        "wh": b15.Wh.weight.detach().clone(),
        "whb": b15.Wh.bias.detach().clone(),
        "eg": b15.e_g.detach().clone(),
        "read": b10.fc.weight.detach().clone(),
    }
    result = consolidate_sentence(b6, b10, board, log)
    assert result["skipped"] is False
    assert torch.equal(stage1.syn.weight.detach(), before["syn"])
    assert torch.equal(b14.Wp.weight.detach(), before["wp"])
    assert torch.equal(b15.Wg.weight.detach(), before["wg"])
    assert torch.equal(b15.Wh.weight.detach(), before["wh"])
    assert torch.equal(b15.Wh.bias.detach(), before["whb"])
    assert torch.equal(b15.e_g.detach(), before["eg"])
    assert not torch.equal(b10.fc.weight.detach(), before["read"])


def test_consolidation_does_not_call_the_character_table() -> None:
    """整理走的是槽。字突触表和文本编码这一步都不被调用。"""
    import s5_arch_consolidate as sc
    import s5_arch_stage1 as stage1mod
    import s5_encode

    calls = {"chars": 0, "encode": 0}
    real_chars = stage1mod.ArchStage1._b1a_b2a_b3
    real_encode = s5_encode.encode_text

    def wrapped_chars(self, *args, **kwargs):
        calls["chars"] += 1
        return real_chars(self, *args, **kwargs)

    def wrapped_encode(*args, **kwargs):
        calls["encode"] += 1
        return real_encode(*args, **kwargs)

    b6 = B6FastLayer()
    b10 = B10Readout()
    board = Blackboard()
    vec = torch.randn(64)
    vec = vec / vec.norm()
    board.slot_active[0] = True
    board.slot_score[0] = 0.8
    board.slot_vec[0, :64] = vec
    then = torch.zeros(1, 20)
    then[0, 2] = 6.0
    before = b10.fc.weight.detach().clone()
    stage1mod.ArchStage1._b1a_b2a_b3 = wrapped_chars
    s5_encode.encode_text = wrapped_encode
    try:
        result = sc.consolidate_kept(
            b6,
            b10,
            board,
            [{"vec64": vec.clone(), "score": 0.8, "logits_at_broadcast": then}],
            lambda: make_b5_lif(beta=0.9),
        )
    finally:
        stage1mod.ArchStage1._b1a_b2a_b3 = real_chars
        s5_encode.encode_text = real_encode
    assert result["skipped"] is False
    assert calls["chars"] == 0
    assert calls["encode"] == 0
    assert not torch.equal(b10.fc.weight.detach(), before)


def test_joint_teach_consolidates_after_each_sentence() -> None:
    """20 条一次教完仍是参照。每一句停后整理。这一条不算通过。"""
    import chendong_n0_full_arch_train as train

    calls = {"outer": 0, "consol": 0}
    logs = []

    def outer(*args, **kwargs):
        calls["outer"] += 1
        write_log = kwargs.get("write_log")
        assert write_log is not None
        logs.append(write_log)
        write_log.append({"vec64": torch.zeros(64), "score": 0.1, "logits_at_broadcast": torch.zeros(1, 20)})
        return {
            "k_stop": 1,
            "stop_reason": "H3_step_cap",
            "n_propositions": 0,
            "halt_history": [],
            "per_step": [],
            "tick_blocked": 0,
            "tick_candidates": 0,
            "replacements": 0,
            "max_active": 0,
            "slots_used": 0,
            "m_abs_sum": 0.0,
            "m_n": 0,
            "final_logits": torch.zeros(1, 20),
        }

    def consol(*args, **kwargs):
        calls["consol"] += 1
        return {"skipped": True, "n_entries": 0, "kept": True}

    real_epochs = train.EPOCHS
    real_outer = train.run_outer_loop
    real_consol = train.consolidate_sentence
    real_acc = train._acc_full_arch
    train.EPOCHS = 1
    train.run_outer_loop = outer
    train.consolidate_sentence = consol
    train._acc_full_arch = lambda *a, **k: 0.0
    try:
        rows = train._facts()
        vocab = train.build_vocab([r["teach"] for r in rows])
        out = train._run_joint(0, vocab, rows, "char")
        assert calls["outer"] == 20
        assert calls["consol"] == 20
        assert len(logs) == 20
        assert out["exam_first"] == 0.0
        assert out["exam_second"] == 0.0
    finally:
        train.EPOCHS = real_epochs
        train.run_outer_loop = real_outer
        train.consolidate_sentence = real_consol
        train._acc_full_arch = real_acc


def test_joint_sweeps_all_rows_before_repeating() -> None:
    """20 条一次教完。每一遍先走完所有条，再进入下一遍。不冻读出。"""
    import chendong_n0_full_arch_train as train
    from s5_arch_blackboard import B10Readout
    from s5_vocab import UNK, Vocab

    assert train.EPOCHS == 8
    vocab = Vocab(
        char_to_id={UNK: 0, "水": 1, "火": 2},
        df={"水": 1, "火": 1},
        n_sentences=2,
        built_at="t",
    )
    rows = [
        {"teach": "水", "exam": "水", "answer": "水", "label": 0},
        {"teach": "火", "exam": "火", "answer": "火", "label": 1},
    ]
    labels: list[object] = []
    frozen = {"n": 0}
    real_freeze = B10Readout.freeze_fc_rows

    def wrapped_freeze(self, rows_to_freeze):
        frozen["n"] += 1
        return real_freeze(self, rows_to_freeze)

    def outer(*_args, **kwargs):
        assert kwargs.get("teach") is True
        # 本轮起走答案头路径（y=None），每条的顺序信号改看 answer_text。
        labels.append(kwargs.get("answer_text"))
        return {
            "k_stop": 1,
            "stop_reason": "H1",
            "n_propositions": 0,
            "halt_history": [],
            "per_step": [],
            "final_logits": torch.zeros(1, 20),
            "m_abs_sum": 0.0,
            "m_n": 1,
            "answer_target_p": 1.0,
        }

    saved = {
        "outer": train.run_outer_loop,
        "consol": train.consolidate_sentence,
        "acc": train._acc_full_arch,
    }
    B10Readout.freeze_fc_rows = wrapped_freeze
    train.run_outer_loop = outer
    train.consolidate_sentence = lambda *_a, **_k: {"skipped": True, "n_entries": 0, "kept": True}
    train._acc_full_arch = lambda *_a, **_k: 0.0
    try:
        train._run_joint(0, vocab, rows, "char")
    finally:
        B10Readout.freeze_fc_rows = real_freeze
        train.run_outer_loop = saved["outer"]
        train.consolidate_sentence = saved["consol"]
        train._acc_full_arch = saved["acc"]
    assert labels == ["水", "火"] * 8
    assert frozen["n"] == 0


def main() -> int:
    test_empty_write_log_is_skipped()
    test_consolidate_changes_b10_weights()
    test_dual_track_gate_and_diag_differ()
    test_identical_readout_copies_fail_the_check()
    test_gate_track_matches_pre_consolidation()
    test_readout_comparison_feeds_the_slot_straight_in()
    test_sleep_log_does_not_disturb_the_live_readout()
    test_forward_ignores_entries_already_in_the_log()
    test_slot_that_goes_dark_this_tick_stays_out_of_the_log()
    test_logged_target_is_that_slots_own_readout()
    test_consolidation_loss_is_current_against_then()
    test_sleep_updates_rows_that_teaching_has_frozen()
    test_top_k_capped_at_eight()
    test_readout_comparison_keeps_the_eight_highest_scores()
    test_sleep_log_has_no_sentence_or_label()
    test_consolidation_steps_adam_once_for_the_chosen_slots()
    test_kept_consolidation_changes_readout_and_leaves_it()
    test_consolidation_reencodes_the_slot_for_eight_ticks()
    test_lit_slot_without_a_logged_readout_is_not_consolidated()
    test_later_log_of_the_same_slot_is_the_target()
    test_stage_end_restore_does_not_wipe_sentence_consolidation()
    test_one_real_sentence_consolidates_the_lit_slots()
    test_consolidation_keeps_only_the_eight_highest_slots()
    test_exam_does_not_run_consolidation()
    test_each_sentence_consolidates_only_its_own_new_log()
    test_phase_two_consolidates_only_the_second_ten_log()
    test_each_sentence_is_swept_eight_times()
    test_consolidation_keeps_the_fast_eligibility_trace()
    test_consolidation_does_not_write_the_main_adam()
    test_consolidation_leaves_the_fast_weight()
    test_consolidation_leaves_character_table_and_gates()
    test_consolidation_does_not_call_the_character_table()
    test_next_sentence_starts_from_the_kept_readout()
    test_many_slots_take_one_step_and_skip_the_outer_loop()
    test_consolidation_updates_frozen_readout_rows_then_freezes_again()
    test_joint_teach_consolidates_after_each_sentence()
    test_joint_sweeps_all_rows_before_repeating()
    print("PASS test_s5_arch_consolidate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
