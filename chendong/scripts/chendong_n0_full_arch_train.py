#!/usr/bin/env python3
"""完备架构一次跑完两阶段。

先教前 10 条、读出对照、再冻住读出前 10 行并加弹性巩固教后 10 条。
哈希臂只换进网那一层，步骤相同。20 条一次教完只作参照。
六条自检没齐就不把考试三数当通过。不翻 hasNeuralSubstrate。
不改 s5_encode.py / s5_substrate.py / s5_slow_fast.py / chendong_pack_jia.py。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import torch
import torch.optim as optim
from torch.nn import functional as F

from _paths import OUTBOX
from chendong_exam_facts import _facts
from s5_answer import AnswerReadout, answer_symbols
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_consolidate import consolidate_sentence, run_dual_track_consolidation, TOP_K as CONSOL_TOP_K
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop, wh_cap_bce
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_vocab import build_vocab
from n0_online_ce_policy import resolve_online_ce

EPOCHS = 8
N_CLS = 20
LAMBDA_EWC = 100.0  # 同 chendong_n0_train.py 已批用值，不是新常数
OLD_ROWS = range(0, 10)


def _acc_full_arch(
    stage1, b6, b10, b14, b15, rows: list[dict], field: str, answer_head=None,
    slot_extra: bool = False, use_front: bool = True, slot_k: int = 1,
) -> float:
    if not rows:
        return 0.0
    device = torch.device("cpu")
    hit = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec[field], device)
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=None, teach=False, k_loop=6, answer_head=answer_head,
            answer_slot_extra=slot_extra, answer_use_front=use_front,
            answer_slot_k=slot_k,
        )
        if answer_head is None:
            pred = int(out["final_logits"].argmax(dim=-1).item())
            ok = pred == int(rec["label"])
        else:
            ok = out["answer_text"] == rec["answer"]
        if ok:
            hit += 1
    return hit / len(rows)


def zero_frozen_b10_moments(opt: torch.optim.Optimizer, b10: B10Readout) -> None:
    """冻行必须真钉死。只把梯度清零时，Adam 仍会用阶段一留下的动量改这些行。"""
    for param in (b10.fc.weight, b10.fc.bias):
        state = opt.state.get(param)
        if not state:
            return
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key][:10] = 0


def _fresh_same_arch(seed: int, vocab, front: str, idf_pow: float = 1.0):
    """对照臂：B4 之后的块与字表臂相同，只换 B2a（front=hash）。"""
    device = torch.device("cpu")
    torch.manual_seed(seed)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9, front=front, idf_pow=idf_pow)
    torch.manual_seed(seed)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    front_params = stage1.hash_fc.parameters() if front == "hash" else stage1.syn.parameters()
    if front == "charmix":
        front_params = list(stage1.syn.parameters()) + list(stage1.hash_fc.parameters())
    opt_wp = optim.Adam(
        list(front_params)
        + list(b10.parameters())
        + list(b14.Wp.parameters())
        + list(b15.Wh.parameters()),
        lr=3e-3,
        weight_decay=0.0,
    )
    opt_wh = opt_wp
    return stage1, b6, b10, b14, b15, opt_wp, opt_wh, device


def _stop_surprise(logits: torch.Tensor, y: int) -> float:
    """停下来那一步答对的惊讶：1−p。答得越准，这个数越小。"""
    scores = logits if logits.dim() == 2 else logits.view(1, -1)
    p = float(torch.softmax(scores, dim=-1)[0, y])
    return 1.0 - p


def _surprise_of(out: dict) -> float | None:
    """answer_target_p 在无答案损失的一拍是 None，跳过而不是崩。"""
    p = out.get("answer_target_p")
    return None if p is None else 1.0 - float(p)


def _empty_live() -> dict:
    return {
        "k_stops": [],
        "stop_reasons": [],
        "pg1_block": 0,
        "pg2_block": 0,
        "n_propositions": 0,
        "n_outer_steps": 0,
        "halt": [],
        "blocked": 0,
        "candidates": 0,
        "samples": 0,
        "samples_with_repl": 0,
        "max_active": 0,
        "slots_used": 0,
        "m_epoch_means": [],
        "surprise_epoch_means": [],
    }


def _absorb(acc: dict, out: dict) -> None:
    acc["k_stops"].append(int(out["k_stop"]))
    acc["stop_reasons"].append(out["stop_reason"])
    acc["n_propositions"] += int(out["n_propositions"])
    acc["n_outer_steps"] += int(out["k_stop"])
    acc["halt"].extend(float(h) for h in out["halt_history"])
    for step in out["per_step"]:
        if step.get("stop") != "H2_prop_gate_fail":
            continue
        if not step.get("pg1", True):
            acc["pg1_block"] += 1
        if not step.get("pg2", True):
            acc["pg2_block"] += 1
    acc["samples"] += 1
    acc["blocked"] += int(out.get("tick_blocked", 0))
    acc["candidates"] += int(out.get("tick_candidates", 0))
    if int(out.get("replacements", 0)) > 0:
        acc["samples_with_repl"] += 1
    acc["max_active"] = max(int(acc["max_active"]), int(out.get("max_active", 0)))
    acc["slots_used"] = max(int(acc["slots_used"]), int(out.get("slots_used", 0)))


def _summarize_live(acc: dict, wp: float, wg: float, wh: float) -> dict:
    reasons = acc["stop_reasons"]
    k_stops = acc["k_stops"]
    steps = max(int(acc["n_outer_steps"]), 1)
    halt_counts: dict[str, int] = {}
    for h in acc["halt"]:
        key = f"{h:.2f}"
        halt_counts[key] = halt_counts.get(key, 0) + 1
    k_counts: dict[str, int] = {}
    for k in k_stops:
        key = str(k)
        k_counts[key] = k_counts.get(key, 0) + 1
    distinct = len(set(k_stops))
    loop_a = distinct >= 2
    loop_b = any(k < 6 and r in ("H1", "H2") for k, r in zip(k_stops, reasons))
    loop_c = any(k >= 2 for k in k_stops)
    loop_d = wp > 0 and wg > 0 and wh > 0
    return {
        "k_stop_counts": k_counts,
        "distinct_k_stop": distinct,
        "h1": reasons.count("H1"),
        "h2": reasons.count("H2"),
        "h3": reasons.count("H3"),
        "prop_yield": acc["n_propositions"] / steps,
        "pg1_block": acc["pg1_block"],
        "pg2_block": acc["pg2_block"],
        "halt_k_counts": halt_counts,
        "delta_Wp": wp,
        "delta_Wg": wg,
        "delta_Wh": wh,
        "loop_live_a": loop_a,
        "loop_live_b": loop_b,
        "loop_live_c": loop_c,
        "loop_live_d": loop_d,
        "note": "教学两段的计数。不进①②③。",
    }


def both_stage_consol_live(phase1: bool, phase2: bool) -> bool:
    """两个教学阶段的回灌都要验收轨和诊断轨读出不同。只过了阶段一不算。"""
    return bool(phase1) and bool(phase2)


def _six_checks(
    *,
    t_info: bool,
    delta_wf: float,
    m_means: list[float],
    surprise_means: list[float],
    blocked: int,
    candidates: int,
    samples: int,
    samples_with_repl: int,
    max_active: int,
    slots_used: int,
    consol_differ: bool,
    loop_a: bool,
    loop_b: bool,
    loop_c: bool,
    loop_d: bool,
    surprise_means_phase2: list[float] | None = None,
) -> dict:
    rate = blocked / max(candidates, 1)
    # 惊讶是停步上的 1−p。|m| 在答对并且变确信时会回升，不能拿来判「越学越不惊讶」。
    surprise = list(surprise_means)
    phase2 = None if surprise_means_phase2 is None else list(surprise_means_phase2)

    def _down(vals: list[float]) -> bool:
        return len(vals) >= 2 and all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))

    # 后 10 条没有遍数时不另判。有一遍只够一个数，不能叫逐遍下降。
    m_down = _down(surprise) and (phase2 is None or phase2 == [] or _down(phase2))
    fast = delta_wf > 0 and m_down
    ng = 0 < rate < 1
    ws = samples_with_repl > 0 and max_active <= 8 and slots_used <= 32
    loop = bool(loop_a and loop_b and loop_c and loop_d)
    checks = {
        "T-INFO": bool(t_info),
        "FAST-LIVE": fast,
        "NG-LIVE": ng,
        "WS-LIVE": ws,
        "CONSOL-LIVE": bool(consol_differ),
        "LOOP-LIVE": loop,
    }
    return {
        **checks,
        "all_six": all(checks.values()),
        "gate_block_rate": rate,
        "delta_Wf": delta_wf,
        "m_epoch_means_phase1": m_means,
        "surprise_epoch_means_phase1": surprise,
        "surprise_epoch_means_phase2": phase2,
        "m_means_strictly_down": m_down,
        "samples": samples,
        "samples_with_replacements": samples_with_repl,
        "max_active": max_active,
        "slots_used": slots_used,
        "note": "六条自检跟这次训练一起记。惊讶看停步的 1−p 是否逐遍变小。不过就不把考试三数当通过。",
    }


def _t_info_score_changes(stage1, b6, b10, text: str, device) -> bool:
    """同一条的 8 拍脉冲倒过来再跑，20 类分数必须变。考试模式，不改权重。"""
    from s5_arch_blackboard import run_one_sample_tick_loop
    from s5_b4_latency import latency_encode

    v = stage1._b1a_b2a_b3(text, device)
    spikes = latency_encode(v, 8, 1.0)

    def _scores(seq: torch.Tensor) -> torch.Tensor:
        stats = run_one_sample_tick_loop(
            v, b6, b10, Blackboard(), make_b5_lif(beta=0.9),
            y=None, teach=False, spikes4_override=seq,
        )
        return stats["acc10_logits"]

    return not torch.allclose(_scores(spikes), _scores(spikes.flip(0)))


def ewc_named_params(stage1, b10, b14, b15, front: str) -> dict:
    """Fisher 只覆盖反传突触。Wf、Wg 走局部规则，不进这份名单。"""
    front_w = stage1.hash_fc.weight if front == "hash" else stage1.syn.weight
    named = {
        "b2a": front_w,
        "b10.fc.weight": b10.fc.weight,
        "b10.fc.bias": b10.fc.bias,
        "b14.Wp.weight": b14.Wp.weight,
        "b15.Wh.weight": b15.Wh.weight,
        "b15.Wh.bias": b15.Wh.bias,
    }
    if front == "hash":
        named["b2a.bias"] = stage1.hash_fc.bias
    return named


def _front_contrast_loss(
    stage1, rows: list[dict], device, tau: float = 0.07, margin: float = 0.0,
    level: str = "current",
) -> torch.Tensor:
    """把前端编码器拉成「考卷问法的电流靠近自己的教句、远离别人的教句」。

    前端电流已 L2 归一，余弦就是点积。每个考卷问法对全部教句做 softmax，
    正样本是自己那条。对称一项（教句找自己考卷）一起算。
    margin>0 时再加一项自动硬负例边距：把「最近的别的教句」压到自己下面 margin。
    不手写配对表——当前哪对最容易被混淆，就压哪对。
    level="current" 用 B3 模拟电流；level="spike" 用 B5 脉冲计数（读出头真正看的表征）。
    """
    def enc(text: str):
        v = stage1._b1a_b2a_b3(text, device).squeeze(0)
        if level == "spike":
            v = stage1.forward_from_current(v.unsqueeze(0)).squeeze(0)
        return v

    teach = torch.stack([enc(r["teach"]) for r in rows])
    exam = torch.stack([enc(r["exam"]) for r in rows])
    teach = F.normalize(teach, dim=-1)
    exam = F.normalize(exam, dim=-1)
    labels = torch.arange(len(rows))
    logits = (exam @ teach.t()) / tau
    loss = F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)
    if margin > 0:
        sim = exam @ teach.t()
        self_sim = sim.diagonal()
        off = sim.clone()
        off.fill_diagonal_(float("-inf"))
        best_other = off.max(dim=-1).values
        loss = loss + torch.relu(margin - (self_sim - best_other)).mean()
    return loss


def _run_protocol(
    seed: int,
    vocab,
    first: list[dict],
    second: list[dict],
    front: str,
    keep_state: bool = False,
    epochs: int | None = None,
    class_weighted: bool = False,
    extra_dim: int = 0,
    aux_detach: bool = False,
    contrast_w: float = 0.0,
    contrast_margin: float = 0.0,
    contrast_tau: float = 0.07,
    contrast_level: str = "current",
    contrast_stage2: bool = False,
    idf_pow: float = 1.0,
    slot_extra: bool = False,
    slot_k: int = 1,
    stop_after_phase1: bool = False,
    online_ce: bool | None = None,
) -> dict:
    """同一套步骤：先教前 10、读出对照走 gate 轨、再冻旧行加 EWC 教后 10。front 只换 B2a。

    stop_after_phase1：阶段一存盘点。默认 False，调用方不传时仍是一个进程跑完两段。
    online_ce：O8 每拍 CE；None 时读 n0-o8-merge-policy-v0 / N0_ONLINE_CE。
    """
    oc = resolve_online_ce(online_ce)
    stage1, b6, b10, b14, b15, opt_wp, opt_wh, device = _fresh_same_arch(
        seed, vocab, front, idf_pow=idf_pow
    )
    head_extra_dim = (64 if int(extra_dim) > 0 else 0) + (64 if slot_extra else 0)
    use_front = int(extra_dim) > 0
    answer_head = AnswerReadout(answer_symbols(first + second), extra_dim=head_extra_dim)
    if class_weighted:
        from s5_answer import symbol_weights

        answer_head.class_weight = symbol_weights(answer_head.symbols, first + second)
    opt_wp.add_param_group({"params": list(answer_head.parameters()), "lr": 3e-3, "weight_decay": 0.0})
    n_epoch = EPOCHS if epochs is None else epochs
    wp0 = b14.Wp.weight.detach().clone()
    wg0 = b15.Wg.weight.detach().clone()
    wh0 = b15.Wh.weight.detach().clone()
    wf0 = b6.Wf.detach().clone()
    live = _empty_live()
    write_log: list[dict] = []

    for _epoch in range(n_epoch):
        epoch_abs = 0.0
        epoch_n = 0
        epoch_surp = 0.0
        epoch_sent = 0
        for rec in first:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            n_log = len(write_log)
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=True, k_loop=6,
                train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
                write_log=write_log, wh_cap_supervise=True,
                online_ce=oc,
                answer_head=answer_head, answer_text=rec["answer"],
                answer_extra_detach=aux_detach,
                answer_slot_extra=slot_extra,
                answer_use_front=use_front,
                answer_slot_k=slot_k,
            )
            consolidate_sentence(b6, b10, bb, write_log[n_log:])
            _absorb(live, out)
            epoch_abs += float(out["m_abs_sum"])
            epoch_n += int(out["m_n"])
            surp = _surprise_of(out)
            if surp is not None:
                epoch_surp += surp
                epoch_sent += 1
        live["m_epoch_means"].append(epoch_abs / epoch_n if epoch_n else 0.0)
        live["surprise_epoch_means"].append(epoch_surp / epoch_sent if epoch_sent else 0.0)
        if contrast_w > 0:
            # 显式把前端编码拉成「同事实近、异事实远」，不再只靠写字损失间接去塑。
            opt_wp.zero_grad(set_to_none=True)
            (
                _front_contrast_loss(
                    stage1, first, device, tau=contrast_tau,
                    margin=contrast_margin, level=contrast_level,
                ) * contrast_w
            ).backward()
            opt_wp.step()

    exam_first_pre = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    consol = run_dual_track_consolidation(b10, write_log)
    b10.load_state_dict(consol["gate_state"])
    exam_after_consol = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    assert abs(exam_after_consol - exam_first_pre) < 1e-9, "gate 轨 exam_first 应与回灌前一致"
    gate_w = b10.fc.weight.detach().clone()
    b10.load_state_dict(consol["diag_state"])
    consol_differ = not torch.equal(b10.fc.weight.detach(), gate_w)
    exam_first_diag = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    b10.load_state_dict(consol["gate_state"])

    named_ewc = ewc_named_params(stage1, b10, b14, b15, front)
    named_ewc["answer.fc.weight"] = answer_head.fc.weight
    named_ewc["answer.fc.bias"] = answer_head.fc.bias
    fisher = {n: torch.zeros_like(p) for n, p in named_ewc.items()}
    for rec in first:
        for p in named_ewc.values():
            p.grad = None
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["teach"], device)
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=None, teach=False, k_loop=6,
            answer_head=answer_head, answer_text=rec["answer"],
            answer_extra_detach=aux_detach,
                answer_slot_extra=slot_extra,
                answer_use_front=use_front,
                answer_slot_k=slot_k,
        )
        loss = out["answer_loss"]
        bce = wh_cap_bce(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9))
        if bce is not None:
            loss = loss + bce
        loss.backward()
        for n, p in named_ewc.items():
            if p.grad is not None:
                fisher[n] = fisher[n] + p.grad.detach() ** 2
    for n in fisher:
        fisher[n] = fisher[n] / max(len(first), 1)
    theta_star = {n: p.detach().clone() for n, p in named_ewc.items()}
    opt_wp.zero_grad(set_to_none=True)
    exam_first = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    assert abs(exam_first - exam_after_consol) < 1e-9, "Fisher 前向不改权，换问法应与回灌后一致"

    b10.freeze_fc_rows(OLD_ROWS)
    b10.zero_frozen_adam_moments(opt_wp)
    if stop_after_phase1:
        return {
            "phase_done": 1,
            "seed": seed,
            "front": front,
            "idf_pow": float(idf_pow),
            "epochs": int(n_epoch),
            "class_weighted": bool(class_weighted),
            "extra_dim": int(extra_dim),
            "aux_detach": bool(aux_detach),
            "contrast_w": float(contrast_w),
            "contrast_margin": float(contrast_margin),
            "contrast_tau": float(contrast_tau),
            "contrast_level": contrast_level,
            "contrast_stage2": bool(contrast_stage2),
            "slot_extra": bool(slot_extra),
            "slot_k": int(slot_k),
            "use_front": bool(use_front),
            "stage1": stage1.state_dict(),
            "b6": b6.state_dict(),
            "b10": b10.state_dict(),
            "b14": b14.state_dict(),
            "b15": b15.state_dict(),
            "answer_head": answer_head.state_dict(),
            "symbols": list(answer_head.symbols),
            "class_weight": None if answer_head.class_weight is None else answer_head.class_weight.detach().cpu(),
            "opt_wp": opt_wp.state_dict(),
            "fisher": {k: v.detach().cpu() for k, v in fisher.items()},
            "theta_star": {k: v.detach().cpu() for k, v in theta_star.items()},
            "wf0": wf0.cpu(),
            "wp0": wp0.cpu(),
            "wg0": wg0.cpu(),
            "wh0": wh0.cpu(),
            "m_epoch_means": list(live["m_epoch_means"]),
            "surprise_epoch_means": list(live["surprise_epoch_means"]),
            "live_counts": {
                "k_stops": list(live["k_stops"]),
                "stop_reasons": list(live["stop_reasons"]),
                "blocked": int(live["blocked"]),
                "candidates": int(live["candidates"]),
                "samples": int(live["samples"]),
                "samples_with_repl": int(live["samples_with_repl"]),
                "max_active": int(live["max_active"]),
                "slots_used": int(live["slots_used"]),
                "pg1_block": int(live.get("pg1_block", 0)),
                "pg2_block": int(live.get("pg2_block", 0)),
                "n_propositions": int(live.get("n_propositions", 0)),
                "n_outer_steps": int(live.get("n_outer_steps", 0)),
            },
            "halt": [float(h) for h in live["halt"]],
            "write_log_entries": len(write_log),
            "consol_differ": bool(consol_differ),
            "exam_first": float(exam_first),
            "exam_first_diag": float(exam_first_diag),
            "consol_live_pass": bool(consol["consol_live_pass"]),
            "n_entries_used": consol["consolidation"].get("n_entries", 0),
            "total_kl": consol["consolidation"].get("total_kl"),
            "rng": torch.get_rng_state(),
        }

    write_log_stage2: list[dict] = []
    surprise_phase2: list[float] = []
    for _epoch in range(n_epoch):
        epoch_surp = 0.0
        epoch_sent = 0
        for rec in second:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            n_log = len(write_log_stage2)
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=True, k_loop=6,
                train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
                write_log=write_log_stage2, wh_cap_supervise=True,
                ewc={"fisher": fisher, "theta_star": theta_star, "lambda": LAMBDA_EWC, "named_params": named_ewc},
                online_ce=oc,
                answer_head=answer_head, answer_text=rec["answer"],
                answer_extra_detach=aux_detach,
                answer_slot_extra=slot_extra,
                answer_use_front=use_front,
                answer_slot_k=slot_k,
            )
            consolidate_sentence(b6, b10, bb, write_log_stage2[n_log:])
            _absorb(live, out)
            surp = _surprise_of(out)
            if surp is not None:
                epoch_surp += surp
                epoch_sent += 1
        surprise_phase2.append(epoch_surp / epoch_sent if epoch_sent else 0.0)
        if contrast_stage2 and contrast_w > 0:
            # 阶段二也把「后10」编码拉成同事实近、异事实远，直接针对 e_2nd 弱。
            opt_wp.zero_grad(set_to_none=True)
            (
                _front_contrast_loss(
                    stage1, second, device, tau=contrast_tau,
                    margin=contrast_margin, level=contrast_level,
                ) * contrast_w
            ).backward()
            opt_wp.step()

    exam_second_pre = _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    retest_pre = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    consol2 = run_dual_track_consolidation(b10, write_log_stage2)
    b10.load_state_dict(consol2["gate_state"])
    exam_second = _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    retest_first = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    assert abs(exam_second - exam_second_pre) < 1e-9, "gate 轨后10题应与回灌前一致"
    assert abs(retest_first - retest_pre) < 1e-9, "gate 轨回头考应与回灌前一致"
    b10.load_state_dict(consol2["diag_state"])
    exam_second_diag = _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    retest_first_diag = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    b10.load_state_dict(consol2["gate_state"])
    consol_differ = both_stage_consol_live(consol_differ, consol2["consol_live_pass"])
    arch_live = _summarize_live(
        live,
        float((b14.Wp.weight.detach() - wp0).norm()),
        float((b15.Wg.weight.detach() - wg0).norm()),
        float((b15.Wh.weight.detach() - wh0).norm()),
    )
    t_info = _t_info_score_changes(stage1, b6, b10, first[0]["teach"], device) if first else False
    six = _six_checks(
        t_info=t_info,
        delta_wf=float((b6.Wf.detach() - wf0).norm()),
        m_means=list(live["m_epoch_means"]),
        surprise_means=list(live["surprise_epoch_means"]),
        surprise_means_phase2=surprise_phase2,
        blocked=int(live["blocked"]),
        candidates=int(live["candidates"]),
        samples=int(live["samples"]),
        samples_with_repl=int(live["samples_with_repl"]),
        max_active=int(live["max_active"]),
        slots_used=int(live["slots_used"]),
        consol_differ=consol_differ,
        loop_a=arch_live["loop_live_a"],
        loop_b=arch_live["loop_live_b"],
        loop_c=arch_live["loop_live_c"],
        loop_d=arch_live["loop_live_d"],
    )
    arch_live["six_checks"] = six

    out = {
        "online_ce": oc,
        "exam_first": exam_first,
        "exam_second": exam_second,
        "retest_first": retest_first,
        "k_stops": list(live["k_stops"]),
        "stop_reasons": list(live["stop_reasons"]),
        "stage2_write_log_entries": len(write_log_stage2),
        "write_log_entries": len(write_log),
        "consol_live_pass": consol["consol_live_pass"],
        "n_entries_used": consol["consolidation"].get("n_entries", 0),
        "total_kl": consol["consolidation"].get("total_kl"),
        "diag_exam_first_after_replay": exam_first_diag,
        "diag_exam_second": exam_second_diag,
        "diag_retest_first": retest_first_diag,
        "phase2_consol_live_pass": consol2["consol_live_pass"],
        "arch_live": arch_live,
        "fisher_wh_sum": float(fisher["b15.Wh.weight"].sum()),
    }
    if keep_state:
        out["state"] = {
            "stage1": stage1.state_dict(),
            "b6": b6.state_dict(),
            "b10": b10.state_dict(),
            "b14": b14.state_dict(),
            "b15": b15.state_dict(),
            "answer_head": answer_head.state_dict(),
            "symbols": list(answer_head.symbols),
            "class_weight": answer_head.class_weight,
            "extra_dim": int(answer_head.extra_dim),
            "slot_extra": bool(slot_extra),
            "slot_k": int(slot_k),
            "contrast_tau": float(contrast_tau),
            "contrast_level": contrast_level,
            "contrast_stage2": bool(contrast_stage2),
            "use_front": bool(use_front),
            "front": front,
            "idf_pow": float(getattr(stage1, "idf_pow", 1.0)),
            "seed": seed,
            "online_ce": oc,
        }
    return out


def continue_answer_phase2(
    resume: dict,
    vocab,
    first: list[dict],
    second: list[dict],
    *,
    return_inference_state: bool = False,
) -> dict:
    """载入阶段一存盘，只教后 10。不沿用上一进程里的模块对象。"""
    seed = int(resume["seed"])
    front = str(resume["front"])
    stage1, b6, b10, b14, b15, opt_wp, opt_wh, device = _fresh_same_arch(
        seed, vocab, front, idf_pow=float(resume.get("idf_pow", 1.0))
    )
    stage1.load_state_dict(resume["stage1"])
    b6.load_state_dict(resume["b6"])
    b10.load_state_dict(resume["b10"])
    b14.load_state_dict(resume["b14"])
    b15.load_state_dict(resume["b15"])
    head_extra = (64 if int(resume["extra_dim"]) > 0 else 0) + (64 if resume.get("slot_extra") else 0)
    answer_head = AnswerReadout(list(resume["symbols"]), extra_dim=head_extra)
    answer_head.load_state_dict(resume["answer_head"])
    if resume.get("class_weight") is not None:
        answer_head.class_weight = resume["class_weight"]
    opt_wp.add_param_group({"params": list(answer_head.parameters()), "lr": 3e-3, "weight_decay": 0.0})
    opt_wp.load_state_dict(resume["opt_wp"])
    torch.set_rng_state(resume["rng"])
    slot_extra = bool(resume.get("slot_extra"))
    use_front = bool(resume.get("use_front"))
    slot_k = int(resume.get("slot_k", 1))
    aux_detach = bool(resume.get("aux_detach"))
    n_epoch = int(resume["epochs"])
    contrast_w = float(resume.get("contrast_w", 0.0))
    contrast_margin = float(resume.get("contrast_margin", 0.0))
    contrast_tau = float(resume.get("contrast_tau", 0.07))
    contrast_level = resume.get("contrast_level", "current")
    contrast_stage2 = bool(resume.get("contrast_stage2"))
    named_ewc = ewc_named_params(stage1, b10, b14, b15, front)
    named_ewc["answer.fc.weight"] = answer_head.fc.weight
    named_ewc["answer.fc.bias"] = answer_head.fc.bias
    fisher = {n: resume["fisher"][n].detach().to(p.device) for n, p in named_ewc.items()}
    theta_star = {n: resume["theta_star"][n].detach().to(p.device) for n, p in named_ewc.items()}
    b10.freeze_fc_rows(OLD_ROWS)
    b10.zero_frozen_adam_moments(opt_wp)
    counts = resume["live_counts"]
    live = _empty_live()
    live.update(counts)
    live["halt"] = list(resume.get("halt") or [])
    live["m_epoch_means"] = list(resume["m_epoch_means"])
    live["surprise_epoch_means"] = list(resume["surprise_epoch_means"])
    wf0 = resume["wf0"]
    wp0 = resume["wp0"]
    wg0 = resume["wg0"]
    wh0 = resume["wh0"]
    consol_differ = bool(resume["consol_differ"])
    exam_first = float(resume["exam_first"])
    exam_first_diag = float(resume["exam_first_diag"])
    # 旧盘无字段时默认整句 CE，与阶段一训练方式一致。
    oc = bool(resume.get("online_ce", False))

    write_log_stage2: list[dict] = []
    surprise_phase2: list[float] = []
    for _epoch in range(n_epoch):
        epoch_surp = 0.0
        epoch_sent = 0
        for rec in second:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            n_log = len(write_log_stage2)
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=True, k_loop=6,
                train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
                write_log=write_log_stage2, wh_cap_supervise=True,
                ewc={"fisher": fisher, "theta_star": theta_star, "lambda": LAMBDA_EWC, "named_params": named_ewc},
                online_ce=oc,
                answer_head=answer_head, answer_text=rec["answer"],
                answer_extra_detach=aux_detach,
                answer_slot_extra=slot_extra,
                answer_use_front=use_front,
                answer_slot_k=slot_k,
            )
            consolidate_sentence(b6, b10, bb, write_log_stage2[n_log:])
            _absorb(live, out)
            surp = _surprise_of(out)
            if surp is not None:
                epoch_surp += surp
                epoch_sent += 1
        surprise_phase2.append(epoch_surp / epoch_sent if epoch_sent else 0.0)
        if contrast_stage2 and contrast_w > 0:
            opt_wp.zero_grad(set_to_none=True)
            (
                _front_contrast_loss(
                    stage1, second, device, tau=contrast_tau,
                    margin=contrast_margin, level=contrast_level,
                ) * contrast_w
            ).backward()
            opt_wp.step()

    exam_second_pre = _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    retest_pre = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    consol2 = run_dual_track_consolidation(b10, write_log_stage2)
    b10.load_state_dict(consol2["gate_state"])
    exam_second = _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    retest_first = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    b10.load_state_dict(consol2["diag_state"])
    exam_second_diag = _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    retest_first_diag = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k)
    b10.load_state_dict(consol2["gate_state"])
    consol_differ = both_stage_consol_live(consol_differ, consol2["consol_live_pass"])
    arch_live = _summarize_live(
        live,
        float((b14.Wp.weight.detach() - wp0).norm()),
        float((b15.Wg.weight.detach() - wg0).norm()),
        float((b15.Wh.weight.detach() - wh0).norm()),
    )
    t_info = _t_info_score_changes(stage1, b6, b10, first[0]["teach"], device) if first else False
    six = _six_checks(
        t_info=t_info,
        delta_wf=float((b6.Wf.detach() - wf0).norm()),
        m_means=list(live["m_epoch_means"]),
        surprise_means=list(live["surprise_epoch_means"]),
        surprise_means_phase2=surprise_phase2,
        blocked=int(live["blocked"]),
        candidates=int(live["candidates"]),
        samples=int(live["samples"]),
        samples_with_repl=int(live["samples_with_repl"]),
        max_active=int(live["max_active"]),
        slots_used=int(live["slots_used"]),
        consol_differ=consol_differ,
        loop_a=arch_live["loop_live_a"],
        loop_b=arch_live["loop_live_b"],
        loop_c=arch_live["loop_live_c"],
        loop_d=arch_live["loop_live_d"],
    )
    out = {
        "online_ce": oc,
        "exam_first": exam_first,
        "exam_second": exam_second,
        "retest_first": retest_first,
        "exam_second_pre": exam_second_pre,
        "retest_pre": retest_pre,
        "diag_exam_second": exam_second_diag,
        "diag_retest_first": retest_first_diag,
        "diag_exam_first": exam_first_diag,
        "all_six": six.get("all_six"),
        "FAST-LIVE": six.get("FAST-LIVE"),
        "six_checks": {k: six.get(k) for k in ("T-INFO", "FAST-LIVE", "NG-LIVE", "WS-LIVE", "CONSOL-LIVE", "LOOP-LIVE", "all_six")},
        "surprise_phase2": [round(float(x), 4) for x in surprise_phase2],
        "replayed_first_ten": False,
        "phase2_consol_live_pass": consol2["consol_live_pass"],
    }
    if return_inference_state:
        out["inference_blob"] = {
            "stage1": stage1.state_dict(),
            "b6": b6.state_dict(),
            "b10": b10.state_dict(),
            "b14": b14.state_dict(),
            "b15": b15.state_dict(),
            "answer_head": answer_head.state_dict(),
            "symbols": list(resume["symbols"]),
            "extra_dim": int(resume.get("extra_dim", 0)),
            "front": front,
            "slot_extra": bool(resume.get("slot_extra")),
            "slot_k": int(resume.get("slot_k", 1)),
            "use_front": bool(resume.get("use_front")),
        }
    return out


def _run_joint(seed: int, vocab, rows: list[dict], front: str, slot_extra: bool = False, use_front: bool = True, slot_k: int = 1) -> dict:
    """20 条一次教完，不分前后阶段、不冻结。每一句停后仍整理。只作参照，不进①②③。"""
    oc = resolve_online_ce()
    stage1, b6, b10, b14, b15, opt_wp, opt_wh, device = _fresh_same_arch(seed, vocab, front)
    answer_head = AnswerReadout(answer_symbols(rows), extra_dim=64)
    opt_wp.add_param_group({"params": list(answer_head.parameters()), "lr": 3e-3, "weight_decay": 0.0})
    first, second = rows[:10], rows[10:]
    write_log: list[dict] = []
    for _epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            n_log = len(write_log)
            run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=True, k_loop=6,
                train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
                write_log=write_log, wh_cap_supervise=True,
                online_ce=oc,
                answer_head=answer_head, answer_text=rec["answer"],
            )
            consolidate_sentence(b6, b10, bb, write_log[n_log:])
    return {
        "exam_first": _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k),
        "exam_second": _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam", answer_head, slot_extra=slot_extra, use_front=use_front, slot_k=slot_k),
    }


def _compare_lines(
    exam_first: float,
    hash_first: float,
    exam_second: float,
    hash_second: float,
    retest_first: float,
    hash_retest: float,
) -> dict[str, bool]:
    """换问法前 10 条不低于对照。后 10 条和再考前 10 条必须严格更高。打平算失败。"""
    return {
        "line1_pass": exam_first >= hash_first,
        "line2_pass": exam_second > hash_second,
        "line3_pass": retest_first > hash_retest,
    }


def _three_seeds_pass(results: list[dict]) -> bool:
    """三个种子都要过六条检查，三条线都要过。缺一个种子，或缺一条，不算通过。"""
    if [r.get("seed") for r in results] != [0, 1, 2]:
        return False
    for r in results:
        six = ((r.get("arch_live") or {}).get("six_checks") or {}).get("all_six")
        gate = r.get("gate") or {}
        if six is not True or gate.get("published") is not True:
            return False
        if not (gate.get("line1_pass") and gate.get("line2_pass") and gate.get("line3_pass")):
            return False
    return True


def _five_seed_summary(results: list[dict]) -> dict:
    """多种子旁证聚合：每种子各条自检是否通过（不改官方 3 种子判据）。

    只读 results，不改 _three_seeds_pass 的判据；官方过门仍只看 seeds==[0,1,2]。
    用于按项目惯例核「六条自检 / 各条线」在更多种子下稳不稳。
    """
    six_names = ["T-INFO", "FAST-LIVE", "NG-LIVE", "WS-LIVE", "CONSOL-LIVE", "LOOP-LIVE"]
    per_seed = []
    for r in results:
        six = ((r.get("arch_live") or {}).get("six_checks") or {})
        gate = r.get("gate") or {}
        per_seed.append({
            "seed": r.get("seed"),
            "all_six": bool(six.get("all_six")),
            "six": {k: six.get(k) for k in six_names},
            "line1_pass": gate.get("line1_pass"),
            "line2_pass": gate.get("line2_pass"),
            "line3_pass": gate.get("line3_pass"),
        })
    n = len(per_seed)
    if not n:
        return {"n_seeds": 0}
    return {
        "n_seeds": n,
        "seeds": [p["seed"] for p in per_seed],
        "all_six_count": sum(1 for p in per_seed if p["all_six"]),
        "six_pass_counts": {k: sum(1 for p in per_seed if p["six"].get(k)) for k in six_names},
        "line_pass_counts": {
            "line1": sum(1 for p in per_seed if p["line1_pass"]),
            "line2": sum(1 for p in per_seed if p["line2_pass"]),
            "line3": sum(1 for p in per_seed if p["line3_pass"]),
        },
        "per_seed": per_seed,
        "note": "旁证聚合，不改官方 3 种子判据；官方过门仍只看 seeds==[0,1,2]。",
    }


def _publish_gate(six_ok: bool, scores: dict) -> dict:
    """六条自检没齐就不出这轮三数。原始分数留在参照栏。"""
    if six_ok:
        return {"published": True, "reason": None, **scores}
    return {
        "published": False,
        "reason": "六条自检未齐，本轮三数不出",
        **{k: None for k in scores},
    }


def run_stage1(seed: int) -> dict:
    rows = _facts()
    first, second = rows[:10], rows[10:]
    vocab = build_vocab([r["teach"] for r in rows])
    char = _run_protocol(seed, vocab, first, second, "char")
    paired = _run_protocol(seed, vocab, first, second, "hash")
    joint_char = _run_joint(seed, vocab, rows, "char")
    joint_hash = _run_joint(seed, vocab, rows, "hash")
    six_ok = bool(char["arch_live"]["six_checks"]["all_six"])
    lines = _compare_lines(
        char["exam_first"],
        paired["exam_first"],
        char["exam_second"],
        paired["exam_second"],
        char["retest_first"],
        paired["retest_first"],
    )
    raw_scores = {
        "exam_first_full_arch": char["exam_first"],
        "exam_first_hash_paired": paired["exam_first"],
        "line1_pass": lines["line1_pass"],
        "exam_second_full_arch": char["exam_second"],
        "exam_second_hash_paired": paired["exam_second"],
        "line2_pass": lines["line2_pass"],
        "retest_first_full_arch": char["retest_first"],
        "retest_first_hash_paired": paired["retest_first"],
        "line3_pass": lines["line3_pass"],
    }
    gate = _publish_gate(six_ok, raw_scores)
    return {
        "seed": seed,
        "gate": gate,
        "exam_first_full_arch": gate["exam_first_full_arch"],
        "exam_first_hash_paired": gate["exam_first_hash_paired"],
        "line1_pass": gate["line1_pass"],
        "exam_second_full_arch": gate["exam_second_full_arch"],
        "exam_second_hash_paired": gate["exam_second_hash_paired"],
        "line2_pass": gate["line2_pass"],
        "retest_first_full_arch": gate["retest_first_full_arch"],
        "retest_first_hash_paired": gate["retest_first_hash_paired"],
        "line3_pass": gate["line3_pass"],
        "lambda_ewc": LAMBDA_EWC,
        "stage2_write_log_entries": char["stage2_write_log_entries"],
        "k_stop_distribution": sorted(set(char["k_stops"])),
        "stop_reason_counts": {r: char["stop_reasons"].count(r) for r in set(char["stop_reasons"])},
        "vocab_size": vocab.size,
        "hash_arm": "同一张网、同一套步骤（先教前10、回灌走gate、冻旧行+EWC教后10），只把字突触换成哈希突触",
        "arch_live": char["arch_live"],
        "consolidate": {
            "write_log_entries": char["write_log_entries"],
            "consol_live_pass": char["consol_live_pass"],
            "n_entries_used": char["n_entries_used"],
            "top_k_cap": CONSOL_TOP_K,
            "total_kl": char["total_kl"],
            "diag_exam_first_after_replay": char["diag_exam_first_after_replay"],
            "note": "diag_exam_first_after_replay 只是回灌增益诊断栏，不进①号过门判据（exam_first 走 gate 轨）",
        },
        "diagnostic": {
            "joint_char": joint_char,
            "joint_hash_paired": joint_hash,
            "joint_not_below_hash": (
                joint_char["exam_first"] >= joint_hash["exam_first"]
                and joint_char["exam_second"] >= joint_hash["exam_second"]
            ),
            "note": "联合训一次看全 20 条，只作参照，不进①②③过门",
            "raw_scores": raw_scores,
            "raw_scores_note": "自检未齐时考试栏留空，原始分数只留在这里，不当通过",
        },
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="完备架构全接训练（默认 3 种子，写官方 latest）")
    ap.add_argument("--seeds", default="0,1,2",
                    help="逗号分隔多种子；默认 0,1,2=官方件。多于默认三数集合时须显式 --out，避免覆盖官方件。")
    ap.add_argument("--out", default="n0-full-arch-train-latest.json",
                    help="输出文件名（在 OUTBOX 下）。")
    args = ap.parse_args(argv)

    seeds = [int(x) for x in args.seeds.split(",")]
    official = seeds == [0, 1, 2] and args.out == "n0-full-arch-train-latest.json"
    if seeds != [0, 1, 2] and args.out == "n0-full-arch-train-latest.json":
        raise SystemExit(
            "非默认三数集合（--seeds）会覆盖官方件；请显式 --out <旁证文件>，官方件仍由默认跑法单独刷。"
        )
    results = [run_stage1(s) for s in seeds]

    payload = {
        "schema": "chendong-n0-full-arch-train-v0",
        "ok": True,
        "online_ce_default": resolve_online_ce(),
        "online_ce_policy": "chendong/config/n0-o8-merge-policy-v0.json",
        "has_neural_substrate": False,
        "decides_complete_architecture": False,
        "stage": "阶段一+阶段末读出对照+阶段二(旧行冻结+EWC)全接，①②③三数首次一起出",
        "spec": "docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 运行原理",
        "seeds": seeds,
        "results": results,
        "scores_are_a_pass": _three_seeds_pass(results),
        "five_seed_robustness": _five_seed_summary(results),
        "is_official_three_seed": official,
        "note": (
            "第一次把B1a-B15+巩固+阶段二串成一条真训练流水线，①②③三数首次一起"
            "出（此前只有①）。阶段二：Fisher 用阶段一结束后当前权重对教前10算"
            "（teach=False，不碰Wf/Wg局部规则），冻b10旧10类输出行，教后10用"
            "EWC(λ=100，同chendong_n0_train.py已批值)继续在同一套权重上训练"
            "（不重开网络），G4\"旧行冻结+EWC已批手段\"字面落地。并排对照是同一张网、"
            "同一套步骤，只把字突触换成哈希突触。"
            "三数不预设结论，照实报，不因为想让它过就调判据。"
            "不改s5_encode.py/s5_substrate.py/s5_slow_fast.py/chendong_pack_jia.py。"
            "不翻hasNeuralSubstrate。"
        ),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / args.out
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
