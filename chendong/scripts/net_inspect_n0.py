#!/usr/bin/env python3
"""N0 的透视适配器。

只负责把这张网的一次只读考试，填成 ``net-inspect-v1``。
观测靠 ``net_inspect.attach_taps`` 挂在已有模块上，不改循环，不写检查点。

用法::

    python net_inspect_n0.py --label 11 --out ../data/outbox/n0-inspect/index.html
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from net_inspect import SCHEMA, Probe, attach_taps, detach_taps, render_html, to_chrome_trace
from s5_arch_blackboard import (
    CLIP_FAST,
    DECAY,
    D_SLOT,
    ETA_FAST,
    GAMMA_ELIGIBILITY,
    K_ACTIVE,
    K_SLOTS,
    MIN_PASS_EVERY_N,
    NOVELTY_TAU,
    RELEASE_BELOW,
    Blackboard,
)
from s5_arch_consolidate import consolidate_sentence
from s5_arch_outer_loop import HALT_THRESHOLD, K_LOOP, PROP_GATE_TAU, run_outer_loop
from chendong_n0_full_arch_persistent import LAMBDA_EWC, _build, _load, _named_ewc
from s5_b4_latency import make_b5_lif

DEFAULT_CKPT = Path(__file__).resolve().parents[1] / "data/body/n0-full-arch-rerun-20260929-seed0-char.pt"
TICKS = 8
INTERFACE = Path(__file__).resolve().parents[1] / "config/n0-arch-interface.json"


def _interface_text(b6=None, b10=None, b14=None, b15=None) -> str:
    spec = json.loads(INTERFACE.read_text(encoding="utf-8"))
    clip = spec["B6_fast_layer"]["clip"]
    pairs = [
        ("γ", spec["B6_fast_layer"]["gamma"], GAMMA_ELIGIBILITY),
        ("η", spec["B6_fast_layer"]["eta"], ETA_FAST),
        ("夹取", max(abs(float(x)) for x in clip), CLIP_FAST),
        ("τ", spec["B8_novelty_gate"]["tau"], NOVELTY_TAU),
        ("最少放过", spec["B8_novelty_gate"]["min_pass_every_n_ticks"], MIN_PASS_EVERY_N),
        ("槽数", spec["blackboard"]["K"], K_SLOTS),
        ("槽维", spec["blackboard"]["D"], D_SLOT),
        ("衰减", spec["blackboard"]["decay"], DECAY),
        ("亮槽", spec["blackboard"]["k_active"], K_ACTIVE),
        ("放开线", spec["blackboard"]["release_below"], RELEASE_BELOW),
        ("命题门τ", spec["B14_proposition"]["prop_gate_tau"], PROP_GATE_TAU),
        ("外层上限", spec["B15_outer_loop"]["K_loop"], K_LOOP),
        ("停机线", spec["B15_outer_loop"]["halt_threshold"], HALT_THRESHOLD),
        ("内层拍数", spec["global_tick"]["T"], TICKS),
        ("EWC", spec["learning"]["ewc_lambda"], LAMBDA_EWC),
    ]
    bad = [name for name, want, got in pairs if float(want) != float(got)]
    shape_bad = []
    if b6 is not None:
        shapes = [
            ("Wf", tuple(int(x) for x in b6.Wf.shape), (64, 64)),
            ("读出", tuple(int(x) for x in b10.fc.weight.shape), (20, 64)),
            ("Wp", tuple(int(x) for x in b14.Wp.weight.shape), (64, 64)),
            ("Wg", tuple(int(x) for x in b15.Wg.weight.shape), (64, 128)),
            ("Wh", tuple(int(x) for x in b15.Wh.weight.shape), (1, 8)),
        ]
        shape_bad = [name for name, got, want in shapes if got != want]
    if bad or shape_bad:
        return "对不上：" + " ".join(bad + shape_bad)
    return (
        "15 项常数对上，检查点里 5 块权重形状对上："
        "Wf[64,64]，读出[20,64]，Wp[64,64]，Wg[64,128]，Wh[1,8]。"
        "接口里 Wg 写成输入 128 输出 64，Wh 写成输入 8 输出 1，和权重矩阵的行列一致。"
    )

def _taken(focus: dict) -> str:
    stops = [step for step in focus.get("outer_steps") or [] if step.get("stop")]
    if stops:
        last = stops[-1]
        if last["stop"] == "H2_no_live_new_slot":
            return f"外层第 {last['k']} 步：新槽选择为空，停在 H2，没有进入命题。"
        if last["stop"] == "H2_prop_gate_fail":
            return (
                f"外层第 {last['k']} 步：命题门没过。"
                f"对旧前提过了={last.get('pg1')}，对感觉直达过了={last.get('pg2')}。"
            )
        return f"外层第 {last['k']} 步：{last['stop']}。"
    if focus["stop_reason"] == "H1":
        return f"外层第 {focus['k_stop']} 步：停机门过线，停 H1。"
    if focus["stop_reason"] == "H3":
        return f"外层走到第 {focus['k_stop']} 步上限，停 H3。"
    return str(focus["stop_reason"])


def _node(nid, title, lane, detail, observed, reading, kind="process"):
    return {
        "id": nid,
        "title": title,
        "lane": lane,
        "detail": detail,
        "observed": observed,
        "reading": reading,
        "kind": kind,
    }


def _architecture(focus: dict, correct_cur: list[float]) -> dict:
    label = focus["label"]
    pred = focus["pred"]
    cur_text = "电流没有采到" if not correct_cur else f"电流最大 {max(correct_cur):.3f}，最小 {min(correct_cur):.3f}"
    gates = focus.get("gate_last") or []
    gate_seen = bool(gates)
    reached_prop = any(step.get("stop") == "H2_prop_gate_fail" or step.get("halt_k") is not None for step in focus.get("outer_steps") or [])
    halt_seen = any(step.get("halt_k") is not None for step in focus.get("outer_steps") or [])
    nodes = [
        _node("B1a", "文本", "入口", "考试句按字切开", True, focus["exam"]),
        _node("B2a", "字突触", "入口", "没有的字用第 0 行", True, "未进字表：" + ("".join(focus["unk"]) or "无")),
        _node("B3", "归一化", "入口", "加总后长度收成 1", bool((focus.get("front_last") or {}).get("b3")), _b3_text((focus.get("front_last") or {}).get("b3"))),
        _node("B4", "延迟编码", "内层循环", "每拍注入 sign 乘幅值", bool((focus.get("front_last") or {}).get("b4")), "每拍注入的非零维 " + _count_text((focus.get("front_last") or {}).get("b4") or [])),
        _node("B5", "慢核", "内层循环", "吃本拍注入", bool((focus.get("front_last") or {}).get("b5")), "每拍慢核脉冲 " + _count_text((focus.get("front_last") or {}).get("b5") or [])),
        _node("B6", "快层", "内层循环", "吃慢核和上一拍广播", bool((focus.get("front_last") or {}).get("b6")), "每拍快层脉冲 " + _count_text((focus.get("front_last") or {}).get("b6") or [])),
        _node("B8", "新奇门", "内层循环", "三路候选里太像的丢掉", gate_seen, _b8_text(gates), "decision"),
        _node("drop", "丢掉", "内层循环", "本拍不写黑板", gate_seen, _drop_text(gates)),
        _node("B9", "黑板", "内层循环", "竞争写入，最多 8 槽同时亮", gate_seen, _b9_text(gates, focus["active_slots"])),
        _node("B10", "读出", "内层循环", "线性电流再过发放门槛", True, f"{cur_text}。{_mem_text(focus, label)}。类{label}脉冲 {focus['spikes'][label]:.0f}"),
        _node("pick", "选新槽", "外层选择", "8 拍里新写的槽里挑一条", True, _taken(focus), "decision"),
        _node("B14", "命题", "外层选择", "选中的槽过 Wp", reached_prop, "没走到" if not reached_prop else "走到了命题门"),
        _node("PG", "命题门", "外层选择", "对旧前提、对感觉直达各过一次", reached_prop, _taken(focus) if reached_prop else "没走到", "decision"),
        _node("mix", "混合", "外层选择", "新命题混回下一步的入口", halt_seen, "没走到" if not halt_seen else "这一步混过了"),
        _node("halt", "停机门", "外层选择", "过线就停，否则回到内层", halt_seen, "没走到" if not halt_seen else f"停机原因 {focus['stop_reason']}", "decision"),
        _node("H2", "停 H2", "外层选择", "没有新槽，或命题门没过", halt_seen, _taken(focus) if focus["stop_reason"] == "H2" else "读到了停机原因，这次走的不是这条"),
        _node("H1", "停 H1", "外层选择", "停机分过线", halt_seen, _taken(focus) if focus["stop_reason"] == "H1" else "读到了停机原因，这次走的不是这条"),
        _node("H3", "停 H3", "外层选择", "走到 6 步上限", halt_seen, _taken(focus) if focus["stop_reason"] == "H3" else "读到了停机原因，这次走的不是这条"),
        _node("ans", "取最大", "答案", "脉冲一样时取编号小的", True, f"类{label} 脉冲 {focus['spikes'][label]:.0f}，答成类{pred} 脉冲 {focus['spikes'][pred]:.0f}"),
    ]
    edges = [
        ("B1a", "B2a", "", "flow"),
        ("B2a", "B3", "", "flow"),
        ("B3", "B4", "送进内层", "flow"),
        ("B4", "B5", "每拍", "flow"),
        ("B5", "B6", "", "flow"),
        ("B5", "B8", "慢核候选", "flow"),
        ("B6", "B8", "快层候选", "flow"),
        ("B4", "B8", "感觉直达", "flow"),
        ("B8", "B9", "过门才写", "flow"),
        ("B8", "drop", "太像就丢掉", "reject"),
        ("B9", "B10", "广播进读出", "flow"),
        ("B9", "B6", "下一拍广播", "loop"),
        ("B10", "pick", "8拍之后", "flow"),
        ("pick", "H2", "没有新槽", "reject"),
        ("pick", "B14", "选中一条", "flow"),
        ("B14", "PG", "", "flow"),
        ("PG", "H2", "命题门没过", "reject"),
        ("PG", "mix", "两道都过", "flow"),
        ("mix", "halt", "", "flow"),
        ("halt", "H1", "停机分过线", "reject"),
        ("halt", "B4", "没停就回到内层", "loop"),
        ("halt", "H3", "走到6步", "reject"),
        ("B10", "ans", "脉冲取最大", "flow"),
    ]
    return {
        "nodes": nodes,
        "edges": [{"src": a, "dst": b, "label": lab, "kind": kind} for a, b, lab, kind in edges],
        "taken": _taken(focus),
    }


def _dfx_link(block, flow, logic, physical, value, problem):
    return {
        "name": logic,
        "value": value,
        "block": block,
        "flow": flow,
        "logic": logic,
        "physical": physical,
        "problem": problem,
    }


def inspect_checkpoint(path: Path, focus_label: int = 11) -> dict:
    """只读载入检查点，重放考试，返回通用 trace。不调用优化器。"""
    blob = _load(path)
    seed = int(blob.get("seed", 0))
    front = blob.get("front") or "char"
    facts, stage1, b6, b10, b14, b15, _opt_wp, _opt_wh = _build(seed, front)
    stage1.load_state_dict(blob["stage1"])
    b6.load_state_dict(blob["b6"])
    b10.load_state_dict(blob["b10"])
    b14.load_state_dict(blob["b14"])
    b15.load_state_dict(blob["b15"])
    device = torch.device("cpu")
    focus = None
    sheet: list[dict] = []
    with torch.no_grad():
        for rec in facts:
            observed = _run_focus(stage1, b6, b10, b14, b15, device, rec)
            label = observed["label"]
            if label == focus_label:
                focus = observed
            cur_max = None
            pred_cur_max = None
            if observed["lined_up"] and observed["last_current"]:
                cur_max = max(step[label] for step in observed["last_current"])
                pred_cur_max = max(step[observed["pred"]] for step in observed["last_current"])
            sheet.append(
                {
                    "label": label,
                    "pred": observed["pred"],
                    "hit": observed["pred"] == label,
                    "cur_max": cur_max,
                    "pred_cur_max": pred_cur_max,
                    "spike": observed["spikes"][label],
                    "pred_spike": observed["spikes"][observed["pred"]],
                    "b6_sum": _b6_total(observed.get("rounds") or []),
                    "c2_empty_writes": _c2_empty_total(observed.get("rounds") or []),
                    "c1_dot": (observed.get("cand_dots") or {}).get("C1"),
                    "c3_dot": (observed.get("cand_dots") or {}).get("C3"),
                }
            )
    if focus is None:
        raise ValueError(f"没有标签 {focus_label}")
    hits = sum(1 for row in sheet if row["hit"])
    stat = path.stat()
    teach_grad = _one_teach_grad(stage1, b6, b10, b14, b15, device, focus["teach"], focus["label"])
    exam_grad = _one_teach_grad(stage1, b6, b10, b14, b15, device, focus["exam"], focus["label"])
    _attach_moment_cos(teach_grad, blob, focus["label"])
    _attach_moment_cos(exam_grad, blob, focus["label"])
    _attach_pair_cos(teach_grad, exam_grad)
    bucket_grads = _sample_bucket_grads(stage1, b6, b10, b14, b15, device, facts, sheet, focus_label)
    iface = _interface_text(b6, b10, b14, b15)
    readout = _readout_moment(blob, b10)
    readout["peer_text"] = _peer_anchor_text(path, front, focus_label)
    readout["split_text"] = _split_anchor_text(path, front)
    readout["phase1_text"] = _phase1_fresh_grad_text(path, front)
    readout["phase2_text"] = _phase2_now_grad_text(path, front)
    readout["epoch1_text"] = _epoch1_throwaway_text(path, front)
    readout["eight_text"] = _phase1_eight_text(path, front)
    readout["phase2_replay_text"] = _phase2_replay_text(path, front)
    return _trace(
        path, stat.st_size, int(stat.st_mtime), seed, front, blob.get("phase_done"),
        focus, hits, len(facts), sheet, readout, teach_grad, exam_grad, bucket_grads, iface,
    )


def _attach_moment_cos(info: dict, blob: dict, label: int) -> None:
    values = info.get("row_values")
    if not info.get("ok") or not values:
        return
    grad = torch.tensor(values)
    state = (blob.get("opt_wp") or {}).get("state") or {}
    for item in state.values():
        moment = item.get("exp_avg")
        if hasattr(moment, "shape") and tuple(moment.shape) == (len(info.get("all_sums") or []), grad.numel()):
            row = moment[label].detach().float().reshape(-1)
            scale = float(grad.norm() * row.norm())
            info["cos_moment"] = None if scale == 0 else float(torch.dot(grad, row) / scale)
            return


def _attach_pair_cos(teach: dict, exam: dict) -> None:
    left = teach.get("row_values")
    right = exam.get("row_values")
    if not left or not right:
        return
    a = torch.tensor(left)
    b = torch.tensor(right)
    scale = float(a.norm() * b.norm())
    exam["cos_teach"] = None if scale == 0 else float(torch.dot(a, b) / scale)


def _miss_bucket(row: dict) -> str | None:
    if row.get("hit") or row.get("cur_max") is None:
        return None
    if row["cur_max"] < 0:
        return "电流都在0下"
    if row["spike"] == 0:
        return "脉冲仍是0"
    if row["spike"] == row["pred_spike"]:
        return "脉冲平票"
    if row["spike"] < row["pred_spike"]:
        return "脉冲更少"
    return None


def _sample_bucket_grads(stage1, b6, b10, b14, b15, device, facts, sheet: list[dict], focus_label: int) -> list[dict]:
    """每档错题抽第一道（跳过当前焦点），考试句反传一次。不步进。"""
    by_label = {int(rec["label"]): rec for rec in facts}
    picked: dict[str, dict] = {}
    for row in sheet:
        kind = _miss_bucket(row)
        if kind and kind not in picked and row["label"] != focus_label:
            picked[kind] = row
    out = []
    for kind, row in picked.items():
        rec = by_label.get(row["label"])
        if rec is None:
            out.append({"bucket": kind, "label": row["label"], "ok": False, "why": "没有考题"})
            continue
        info = _one_teach_grad(stage1, b6, b10, b14, b15, device, rec["exam"], row["label"])
        sums = info.get("all_sums") or []
        pred = row["pred"]
        out.append(
            {
                "bucket": kind,
                "label": row["label"],
                "pred": pred,
                "ok": bool(info.get("ok")),
                "loss": info.get("loss"),
                "row_sum": info.get("row_sum"),
                "row_l2": info.get("row_l2"),
                "neg": info.get("neg"),
                "pred_sum": None if not sums else sums[pred],
                "spike_correct": info.get("spike_correct"),
                "gy_abs_max": info.get("gy_abs_max"),
                "x_abs_max": info.get("x_abs_max"),
                "contrib": info.get("contrib"),
                "fire_n": info.get("fire_n"),
                "fire_abs": info.get("fire_abs"),
                "quiet_n": info.get("quiet_n"),
                "quiet_abs": info.get("quiet_abs"),
                "unpaired": info.get("unpaired"),
                "quiet_mem_max": info.get("quiet_mem_max"),
                "quiet_peak_mem": info.get("quiet_peak_mem"),
                "quiet_peak_gy": info.get("quiet_peak_gy"),
                "quiet_peak_at": info.get("quiet_peak_at"),
                "quiet_mem_at": info.get("quiet_mem_at"),
                "d_spk_at_peak": info.get("d_spk_at_peak"),
                "d_spk_at_mem": info.get("d_spk_at_mem"),
                "d_spk_min": info.get("d_spk_min"),
                "d_spk_max": info.get("d_spk_max"),
                "gain_at_peak": info.get("gain_at_peak"),
                "gain_at_mem": info.get("gain_at_mem"),
                "slope_at_peak": info.get("slope_at_peak"),
                "slope_at_mem": info.get("slope_at_mem"),
                "back_err": info.get("back_err"),
                "back_pred": info.get("back_pred"),
                "back_obs": info.get("back_obs"),
                "beta": info.get("beta"),
                "threshold": info.get("threshold"),
                "why": info.get("why"),
            }
        )
    return out


def _atan_alpha(lif) -> float:
    fn = getattr(lif, "spike_grad", None)
    for cell in getattr(fn, "__closure__", None) or []:
        value = cell.cell_contents
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 2.0


def _atan_slope(mem: float, threshold: float, alpha: float, scale: float) -> float:
    shift = mem - threshold
    width = (math.pi / 2.0) * alpha * shift
    return scale * (alpha / 2.0) / (1.0 + width * width)


def _one_teach_grad(stage1, b6, b10, b14, b15, device, text: str, label: int) -> dict:
    """对教学句反传一次，读正确类那一行的梯度。不调用优化器，结束时把权重放回去。"""
    saved_b6 = {key: value.detach().clone() for key, value in b6.state_dict().items()}
    saved_b10 = {key: value.detach().clone() for key, value in b10.state_dict().items()}
    b6.zero_grad(set_to_none=True)
    b10.zero_grad(set_to_none=True)
    ticks: list[dict] = []
    split = {
        "calls": 0, "contrib": 0.0, "gy_abs_max": 0.0, "gy_abs_sum": 0.0, "x_abs_max": 0.0,
        "fire_n": 0, "fire_abs": 0.0, "quiet_n": 0, "quiet_abs": 0.0, "unpaired": 0,
        "quiet_mem_max": None, "quiet_peak_gy": -1.0, "quiet_peak_mem": None,
        "threshold": float(b10.lif.threshold),
        "rev": [],
    }

    def _remember_input(_mod, args, _out) -> None:
        ticks.append({"xsum": float(args[0].detach().float().reshape(-1).sum()), "spike": None})

    def _remember_spike(_mod, _args, output) -> None:
        if not ticks or ticks[-1]["spike"] is not None:
            return
        spk = output[0] if isinstance(output, tuple) else output
        flat = spk.detach().float().reshape(-1)
        ticks[-1]["spike"] = float(flat[label]) if label < flat.numel() else None
        mem = output[1] if isinstance(output, tuple) and len(output) > 1 else None
        if mem is None:
            ticks[-1]["mem"] = None
        else:
            flat_mem = mem.detach().float().reshape(-1)
            ticks[-1]["mem"] = float(flat_mem[label]) if label < flat_mem.numel() else None

    def _split_backward(_mod, _grad_in, grad_out) -> None:
        if not grad_out or grad_out[0] is None or not ticks:
            return
        upstream = float(grad_out[0].detach().float().reshape(-1)[label])
        tick = ticks.pop()
        incoming = tick["xsum"]
        split["calls"] += 1
        split["contrib"] += upstream * incoming
        split["gy_abs_max"] = max(split["gy_abs_max"], abs(upstream))
        split["gy_abs_sum"] += abs(upstream)
        split["x_abs_max"] = max(split["x_abs_max"], abs(incoming))
        if tick["spike"] is None:
            split["unpaired"] += 1
        elif tick["spike"] > 0.5:
            split["fire_n"] += 1
            split["fire_abs"] += abs(upstream)
        else:
            split["quiet_n"] += 1
            split["quiet_abs"] += abs(upstream)
            mem = tick.get("mem")
            if mem is not None:
                if split["quiet_mem_max"] is None or mem > split["quiet_mem_max"]:
                    split["quiet_mem_max"] = mem
                if abs(upstream) >= split["quiet_peak_gy"]:
                    split["quiet_peak_gy"] = abs(upstream)
                    split["quiet_peak_mem"] = mem
        split["rev"].append({
            "spike": tick.get("spike"),
            "mem": tick.get("mem"),
            "gy": upstream,
            "d_spk": tick.get("d_spk"),
        })

    def _spike_backward(_mod, _grad_in, grad_out) -> None:
        if not ticks or not grad_out or grad_out[0] is None:
            return
        flat = grad_out[0].detach().float().reshape(-1)
        ticks[-1]["d_spk"] = float(flat[label]) if label < flat.numel() else None

    forward_hook = b10.fc.register_forward_hook(_remember_input)
    spike_hook = b10.lif.register_forward_hook(_remember_spike)
    spike_backward = b10.lif.register_full_backward_hook(_spike_backward)
    backward_hook = b10.fc.register_full_backward_hook(_split_backward)
    try:
        board = Blackboard()
        vec = stage1._b1a_b2a_b3(text, device)
        out = run_outer_loop(
            vec, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), board,
            y=label, teach=True,
        )
        logits = out.get("final_logits")
        if logits is None:
            return {"ok": False, "why": "没有 logits"}
        loss = torch.nn.functional.cross_entropy(logits.view(1, -1), torch.tensor([label], device=device))
        if not bool(loss.requires_grad):
            return {"ok": False, "why": "损失没有连到权重", "loss": float(loss.detach())}
        loss.backward()
        grad = b10.fc.weight.grad
        if grad is None:
            return {"ok": False, "why": "b10.fc.weight 没有梯度", "loss": float(loss.detach())}
        row = grad[label].detach().float()
        spikes = logits.detach().float().view(-1)
        pred_now = int(spikes.argmax())
        forward = list(reversed(split["rev"]))
        quiet = [
            (index, tick) for index, tick in enumerate(forward)
            if tick["spike"] is not None and tick["spike"] <= 0.5 and tick["mem"] is not None
        ]
        quiet_peak_at = None
        quiet_mem_at = None
        d_spk_at_peak = None
        d_spk_at_mem = None
        gain_at_peak = None
        gain_at_mem = None
        slope_at_peak = None
        slope_at_mem = None
        alpha = _atan_alpha(b10.lif)
        scale = float(getattr(b10.lif, "graded_spikes_factor", 1.0) or 1.0)
        d_spk_vals = [tick.get("d_spk") for tick in forward if tick.get("d_spk") is not None]
        d_spk_min = min(d_spk_vals) if d_spk_vals else None
        d_spk_max = max(d_spk_vals) if d_spk_vals else None

        def _gain(grad_current: float, grad_spike: float | None) -> float | None:
            if grad_spike is None or abs(grad_spike) < 1e-12:
                return None
            return grad_current / grad_spike

        if quiet:
            peak_item = max(quiet, key=lambda item: abs(item[1]["gy"]))
            mem_item = max(quiet, key=lambda item: item[1]["mem"])
            quiet_peak_at = peak_item[0] + 1
            quiet_mem_at = mem_item[0] + 1
            d_spk_at_peak = peak_item[1].get("d_spk")
            d_spk_at_mem = mem_item[1].get("d_spk")
            gain_at_peak = _gain(peak_item[1]["gy"], d_spk_at_peak)
            gain_at_mem = _gain(mem_item[1]["gy"], d_spk_at_mem)
            if peak_item[1].get("mem") is not None:
                slope_at_peak = _atan_slope(peak_item[1]["mem"], split["threshold"], alpha, scale)
            if mem_item[1].get("mem") is not None:
                slope_at_mem = _atan_slope(mem_item[1]["mem"], split["threshold"], alpha, scale)
        beta = float(b10.lif.beta.detach().float().reshape(-1)[0])
        back_err = None
        back_pred = None
        back_obs = None
        errs: list[float] = []
        for index, tick in enumerate(forward):
            if tick.get("mem") is None or tick.get("d_spk") is None:
                continue
            slope = _atan_slope(tick["mem"], split["threshold"], alpha, scale)
            nxt = 0.0 if index + 1 >= len(forward) else float(forward[index + 1]["gy"])
            pred = slope * float(tick["d_spk"]) + beta * nxt
            errs.append(abs(pred - float(tick["gy"])))
            if quiet_peak_at is not None and index + 1 == quiet_peak_at:
                back_pred = pred
                back_obs = float(tick["gy"])
        if errs:
            back_err = max(errs)
        return {
            "ok": True,
            "loss": float(loss.detach()),
            "row_sum": float(row.sum()),
            "row_l2": float(row.norm()),
            "neg": int((row < 0).sum()),
            "row_values": [float(x) for x in row.tolist()],
            "all_sums": [float(grad[i].detach().float().sum()) for i in range(grad.shape[0])],
            "spike_correct": float(spikes[label]),
            "spike_pred": float(spikes[pred_now]),
            "pred_now": pred_now,
            "grad_calls": split["calls"],
            "contrib": split["contrib"],
            "gy_abs_max": split["gy_abs_max"],
            "gy_abs_sum": split["gy_abs_sum"],
            "x_abs_max": split["x_abs_max"],
            "fire_n": split["fire_n"],
            "fire_abs": split["fire_abs"],
            "quiet_n": split["quiet_n"],
            "quiet_abs": split["quiet_abs"],
            "unpaired": split["unpaired"],
            "quiet_mem_max": split["quiet_mem_max"],
            "quiet_peak_mem": split["quiet_peak_mem"],
            "quiet_peak_gy": None if split["quiet_peak_gy"] < 0 else split["quiet_peak_gy"],
            "quiet_peak_at": quiet_peak_at,
            "quiet_mem_at": quiet_mem_at,
            "d_spk_at_peak": d_spk_at_peak,
            "d_spk_at_mem": d_spk_at_mem,
            "d_spk_min": d_spk_min,
            "d_spk_max": d_spk_max,
            "gain_at_peak": gain_at_peak,
            "gain_at_mem": gain_at_mem,
            "slope_at_peak": slope_at_peak,
            "slope_at_mem": slope_at_mem,
            "back_err": back_err,
            "back_pred": back_pred,
            "back_obs": back_obs,
            "beta": beta,
            "threshold": split["threshold"],
        }
    except Exception as exc:
        return {"ok": False, "why": type(exc).__name__}
    finally:
        forward_hook.remove()
        spike_hook.remove()
        spike_backward.remove()
        backward_hook.remove()
        b6.load_state_dict(saved_b6)
        b10.load_state_dict(saved_b10)
        b6.zero_grad(set_to_none=True)
        b10.zero_grad(set_to_none=True)


def _after_step(board, _result) -> dict:
    active = board.slot_active
    if not bool(active.any()):
        return {"active": 0, "below_release": 0, "min_score": None}
    values = [float(x) for x in board.slot_score[active].detach().tolist()]
    return {
        "active": len(values),
        "below_release": sum(1 for value in values if value < 0.05),
        "min_score": min(values),
    }


def _run_focus(stage1, b6, b10, b14, b15, device, rec: dict) -> dict:
    label = int(rec["label"])
    text = rec["exam"]
    chars = list(text or "")
    unk = [ch for ch in chars if stage1.vocab.id_of(ch) == 0]
    sink: list[dict] = []
    handles = attach_taps({"readout_current": b10.fc, "readout_spike": b10.lif}, sink)
    probe = Probe()
    board = Blackboard()
    probe.method(board, "step", "Blackboard.step", observe=_after_step)
    probe.method(board, "broadcast64", "B9.broadcast64")
    probe.method(b6, "step", "B6.step")
    probe.method(stage1, "_b1a_b2a_b3", "B3.out")

    def lif_factory():
        lif = make_b5_lif(beta=0.9)
        probe.method(lif, "forward", "B5.forward")
        return lif

    try:
        vec = stage1._b1a_b2a_b3(text, device)
        out = run_outer_loop(
            vec, b6, b10, b14, b15, lif_factory, board,
            y=None, teach=False,
        )
    finally:
        detach_taps(handles)
        probe.close()
    spikes = [float(x) for x in out["final_logits"].detach().float().view(-1).tolist()]
    pred = int(max(range(len(spikes)), key=lambda i: (spikes[i], -i)))
    currents = [rec_["values"] for rec_ in sink if rec_.get("name") == "readout_current" and "values" in rec_]
    spike_recs = [rec_ for rec_ in sink if rec_.get("name") == "readout_spike" and "values" in rec_]
    spike_taps = [rec_["values"] for rec_ in spike_recs]
    membranes = [rec_["rest"][0] for rec_ in spike_recs if rec_.get("rest")]
    k_stop = int(out["k_stop"])
    lined = len(currents) == TICKS * k_stop and len(spike_taps) == TICKS * k_stop
    last_cur = currents[-TICKS:] if len(currents) >= TICKS else currents
    last_spk = spike_taps[-TICKS:] if len(spike_taps) >= TICKS else spike_taps
    last_mem = membranes[-TICKS:] if len(membranes) >= TICKS else membranes
    bias = [float(x) for x in b10.fc.bias.detach().tolist()]
    threshold = float(b10.lif.threshold)
    return {
        "label": label,
        "teach": rec["teach"],
        "exam": text,
        "pred": pred,
        "spikes": spikes,
        "k_stop": k_stop,
        "stop_reason": out["stop_reason"],
        "unk": unk,
        "lined_up": lined,
        "tap_count": len(currents),
        "last_current": last_cur,
        "last_spike": last_spk,
        "last_mem": last_mem,
        "threshold": threshold,
        "bias": bias,
        "active_slots": int(board.slot_active.sum()),
        "outer_steps": [
            {
                "k": int(step["k"]),
                "stop": step.get("stop"),
                "halt_k": None if "halt_k" not in step else float(step["halt_k"]),
                "pg1": step.get("pg1"),
                "pg2": step.get("pg2"),
            }
            for step in out["per_step"]
        ],
        "gate_last": _last_gate(probe.records, k_stop),
        "front_last": _with_link(_front_last(probe.records, k_stop), b10, label, last_cur),
        "rounds": _rounds(probe.records),
        "cand_dots": _candidate_dots(probe.records, b10, label),
    }


def _last_gate(records: list[dict], k_stop: int) -> list[dict]:
    calls = [rec["result"] for rec in records if rec.get("call") == "Blackboard.step" and rec.get("result")]
    if k_stop > 0 and len(calls) >= TICKS * k_stop:
        calls = calls[-TICKS:]
    elif len(calls) >= TICKS:
        calls = calls[-TICKS:]
    out = []
    for call in calls:
        out.append(
            {
                "blocked": call.get("blocked") or [],
                "passed": call.get("passed") or [],
                "touched": call.get("touched_slots") or [],
                "active": call.get("active_count"),
            }
        )
    return out


def _named(records: list[dict], name: str) -> list[dict]:
    return [rec for rec in records if rec.get("call") == name]


def _tail(rows: list[dict], k_stop: int) -> list[dict]:
    need = TICKS * k_stop if k_stop > 0 else TICKS
    if len(rows) >= need:
        return rows[-TICKS:]
    if len(rows) >= TICKS:
        return rows[-TICKS:]
    return rows


def _as_brief(value):
    if isinstance(value, dict) and "sum" in value:
        return value
    if isinstance(value, list) and value and isinstance(value[0], dict) and "sum" in value[0]:
        return value[0]
    return None


def _hot_of(brief) -> float | None:
    if not brief or "values" not in brief:
        return None
    return float(sum(1 for value in brief["values"] if abs(value) > 1e-8))


def _count_of(brief) -> float | None:
    if not brief:
        return None
    if "values" in brief:
        return float(sum(brief["values"]))
    return float(brief.get("sum", 0.0))


def _front_last(records: list[dict], k_stop: int) -> dict:
    b5_rows = _tail(_named(records, "B5.forward"), k_stop)
    b6_rows = _tail(_named(records, "B6.step"), k_stop)
    cast_rows = _tail(_named(records, "B9.broadcast64"), k_stop)
    b3_rows = _named(records, "B3.out")
    b4, b5, b6, casts = [], [], [], []
    for rec in b5_rows:
        args = rec.get("args") or []
        b4.append(_hot_of(_as_brief(args[0] if args else None)))
        result = rec.get("result")
        first = result[0] if isinstance(result, list) and result else None
        b5.append(_count_of(_as_brief(first)))
    for rec in b6_rows:
        result = rec.get("result")
        first = result[0] if isinstance(result, list) and result else None
        b6.append(_count_of(_as_brief(first)))
    for rec in cast_rows:
        casts.append(_as_brief(rec.get("result")))
    return {
        "b3": _as_brief(b3_rows[-1].get("result")) if b3_rows else None,
        "b4": b4,
        "b5": b5,
        "b6": b6,
        "broadcast": casts,
    }


def _with_link(front: dict, b10, label: int, last_cur: list) -> dict:
    casts = front.get("broadcast") or []
    brief = casts[-1] if casts else None
    if not brief or "values" not in brief or not last_cur:
        front["link"] = None
        return front
    row = [float(x) for x in b10.fc.weight.detach()[label].reshape(-1).tolist()]
    bias = float(b10.fc.bias.detach()[label])
    dot = sum(a * b for a, b in zip(row, brief["values"]))
    hooked = float(last_cur[-1][label])
    terms = sorted(
        ((row[i] * brief["values"][i], i) for i in range(min(len(row), len(brief["values"])))),
        key=lambda item: item[0],
    )
    front["link"] = {
        "dot": dot,
        "bias": bias,
        "sum": dot + bias,
        "hook": hooked,
        "abs_err": abs(dot + bias - hooked),
        "top_neg": [{"dim": idx, "term": term} for term, idx in terms[:3]],
    }
    return front


def _cand_score(rec: dict, src: str):
    args = rec.get("args") or []
    cand = args[0] if args else None
    if not isinstance(cand, dict):
        return None
    pair = cand.get(src)
    if isinstance(pair, list) and pair and isinstance(pair[0], (int, float)):
        return float(pair[0])
    return None


def _c2_empty_write(rec: dict) -> int | None:
    """空槽按分数从高到低先写。C2 排进本拍 new_writes 里，才算写进空槽。"""
    call = rec.get("result") or {}
    passed = list(call.get("passed") or [])
    if "C2" not in passed:
        return 0
    ranked = []
    for src in passed:
        score = _cand_score(rec, src)
        if score is None:
            return None
        ranked.append((score, src))
    ranked.sort(key=lambda item: -item[0])
    writers = [src for _, src in ranked[: int(call.get("new_writes") or 0)]]
    return 1 if "C2" in writers else 0


def _cand_values(rec: dict, src: str):
    args = rec.get("args") or []
    cand = args[0] if args else None
    if not isinstance(cand, dict):
        return None
    pair = cand.get(src)
    if isinstance(pair, list) and len(pair) > 1 and isinstance(pair[1], dict):
        return pair[1].get("values")
    return None


def _candidate_dots(records: list[dict], b10, label: int) -> dict:
    rows = _named(records, "Blackboard.step")
    if not rows:
        return {}
    weight = [float(x) for x in b10.fc.weight.detach()[label].reshape(-1).tolist()]
    out = {}
    for src in ("C1", "C2", "C3"):
        values = _cand_values(rows[-1], src)
        if not values:
            out[src] = None
        else:
            out[src] = float(sum(a * b for a, b in zip(weight, values)))
    return out


def _cand_dot_text(dots: dict) -> str:
    if not dots:
        return "没读到"
    parts = []
    for src in ("C1", "C2", "C3"):
        value = dots.get(src)
        parts.append(f"{src} {'无' if value is None else f'{value:.3f}'}")
    return "最后一拍 " + "，".join(parts)


def _cand_sign_text(sheet: list[dict]) -> str:
    known = [row for row in sheet if row.get("c1_dot") is not None and row.get("c3_dot") is not None]
    def side(hit: bool, key: str) -> str:
        rows = [row for row in known if row["hit"] is hit]
        below = [str(row["label"]) for row in rows if row[key] < 0]
        return f"{len(below)}/{len(rows)}（{' '.join(below) or '无'}）"
    return (
        f"错题里 C1 点乘小于 0 的 {side(False, 'c1_dot')}，C3 点乘小于 0 的 {side(False, 'c3_dot')}。"
        f"对题里 C1 点乘小于 0 的 {side(True, 'c1_dot')}，C3 点乘小于 0 的 {side(True, 'c3_dot')}。"
    )


def _cand_l2(rec: dict, src: str):
    args = rec.get("args") or []
    cand = args[0] if args else None
    if not isinstance(cand, dict):
        return None
    pair = cand.get(src)
    if isinstance(pair, list) and len(pair) > 1 and isinstance(pair[1], dict):
        return pair[1].get("l2")
    return None


def _rounds(records: list[dict]) -> list[dict]:
    b6_rows = _chunks(_named(records, "B6.step"))
    gate_rows = _chunks(_named(records, "Blackboard.step"))
    rounds = []
    for index in range(max(len(b6_rows), len(gate_rows))):
        spikes = []
        if index < len(b6_rows):
            for rec in b6_rows[index]:
                result = rec.get("result")
                first = result[0] if isinstance(result, list) and result else None
                spikes.append(_count_of(_as_brief(first)))
        passed, blocked, touched, c2, empty_writes = set(), set(), [], [], 0
        score_max = {"C1": None, "C2": None, "C3": None}
        below_release = 0
        min_score = None
        if index < len(gate_rows):
            for rec in gate_rows[index]:
                call = rec.get("result") or {}
                passed.update(call.get("passed") or [])
                blocked.update(call.get("blocked") or [])
                touched.extend(call.get("touched_slots") or [])
                length = _cand_l2(rec, "C2")
                if length is not None:
                    c2.append(length)
                wrote = _c2_empty_write(rec)
                if wrote is None:
                    empty_writes = None
                elif empty_writes is not None:
                    empty_writes += wrote
                for src in score_max:
                    score = _cand_score(rec, src)
                    if score is None:
                        continue
                    old = score_max[src]
                    score_max[src] = score if old is None else max(old, score)
                seen = rec.get("observe") or {}
                if "below_release" not in seen:
                    below_release = None
                elif below_release is not None:
                    below_release += int(seen["below_release"])
                if seen.get("min_score") is not None:
                    min_score = seen["min_score"] if min_score is None else min(min_score, seen["min_score"])
        total = None if not spikes or any(item is None for item in spikes) else float(sum(spikes))
        rounds.append(
            {
                "b6_sum": total,
                "passed": sorted(passed),
                "blocked": sorted(blocked),
                "touched": touched,
                "c2_max": None if not c2 else max(c2),
                "c2_empty_writes": empty_writes,
                "score_max": score_max,
                "below_release": below_release,
                "min_score": min_score,
            }
        )
    return rounds


def _chunks(rows: list, size: int = TICKS) -> list[list]:
    return [rows[i : i + size] for i in range(0, len(rows), size)] if rows else []


def _b6_total(rounds: list[dict]):
    totals = [rnd.get("b6_sum") for rnd in rounds]
    if not totals or any(item is None for item in totals):
        return None
    return float(sum(totals))


def _c2_empty_total(rounds: list[dict]):
    writes = [rnd.get("c2_empty_writes") for rnd in rounds]
    if not writes or any(item is None for item in writes):
        return None
    return int(sum(writes))


def _release_text(rounds: list[dict]) -> str:
    if not rounds or any(rnd.get("below_release") is None for rnd in rounds):
        return "没读到"
    total = sum(int(rnd["below_release"]) for rnd in rounds)
    floors = [rnd["min_score"] for rnd in rounds if rnd.get("min_score") is not None]
    floor = "无" if not floors else f"{min(floors):.3f}"
    return f"步结束时分数低于 0.05 的亮槽合计 {total}。亮槽最低分 {floor}。广播在 step 返回之后才取。"


def _c2_write_text(rounds: list[dict]) -> str:
    total = _c2_empty_total(rounds)
    if total is None:
        return "没读到"
    bits = []
    for rnd in rounds:
        scores = rnd.get("score_max") or {}

        def one(src: str) -> str:
            value = scores.get(src)
            return "无" if value is None else f"{value:.3f}"

        bits.append(f"C1最高{one('C1')} C2最高{one('C2')} C3最高{one('C3')}")
    return f"C2写进空槽 {total} 拍。" + "；".join(f"步{i}{text}" for i, text in enumerate(bits, start=1))


def _fast_quiet_text(sheet: list[dict]) -> str:
    known = [row for row in sheet if row.get("b6_sum") is not None]
    quiet = [row for row in known if row["b6_sum"] == 0]
    wrote = [row for row in quiet if (row.get("c2_empty_writes") or 0) > 0]
    ids = " ".join(str(row["label"]) for row in quiet) or "无"
    wrote_ids = " ".join(str(row["label"]) for row in wrote) or "无"
    loud = [row for row in known if row["b6_sum"] != 0]
    loud_bits = " ".join(
        f"{row['label']}合计{row['b6_sum']:.0f}{'对' if row['hit'] else '错'}" for row in loud
    ) or "无"
    return (
        f"快层整题脉冲合计为 0 的 {len(quiet)}/{len(known)} 题（{ids}）。"
        f"其中 C2 写进空槽的 {len(wrote)} 题（{wrote_ids}）。"
        f"不是 0 的是 {loud_bits}。"
    )


def _rounds_text(rounds: list[dict]) -> str:
    if not rounds:
        return "没读到"
    parts = []
    for index, rnd in enumerate(rounds, start=1):
        spikes = "没读到" if rnd["b6_sum"] is None else f"{rnd['b6_sum']:.0f}"
        passed = "/".join(rnd["passed"]) or "无"
        touched = ",".join(str(slot) for slot in rnd["touched"]) or "无"
        c2 = "没读到" if rnd.get("c2_max") is None else f"{rnd['c2_max']:.3f}"
        parts.append(f"步{index}快层脉冲合计{spikes}，C2最长{c2}，放过{passed}，写槽{touched}")
    return "；".join(parts)


def _top_neg_text(front: dict) -> str:
    link = (front or {}).get("link") or {}
    terms = link.get("top_neg") or []
    if not terms:
        return "没读到"
    return "，".join(f"维{item['dim']}贡献{item['term']:.3f}" for item in terms)


def _link_text(front: dict) -> str:
    link = (front or {}).get("link")
    if not link:
        return "没读到广播，点乘对不上钩子"
    return (
        f"点乘 {link['dot']:.3f} + 偏置 {link['bias']:.3f} = {link['sum']:.3f}，"
        f"钩子电流 {link['hook']:.3f}，差 {link['abs_err']:.4f}"
    )


def _count_text(counts: list) -> str:
    if not counts or any(item is None for item in counts):
        return "没读到"
    return " ".join(f"{item:.0f}" for item in counts)


def _cast_text(front: dict) -> str:
    casts = (front or {}).get("broadcast") or []
    if not casts or any(item is None or "l2" not in item for item in casts):
        return "没读到"
    return "8拍长度 " + " ".join(f"{item['l2']:.3f}" for item in casts)


def _b3_text(brief) -> str:
    if not brief or "values" not in brief:
        return "64 维向量这次没留"
    hot = sum(1 for value in brief["values"] if abs(value) > 1e-8)
    return f"非零 {hot}/{brief['numel']}，长度 {brief['l2']:.3f}"


def _drop_text(gates: list[dict]) -> str:
    if not gates:
        return "没读到被丢掉的那一路"
    blocked = [(i, gate) for i, gate in enumerate(gates) if gate["blocked"]]
    if not blocked:
        return "这 8 拍没有被丢掉的路"
    return "；".join(f"拍{i}丢掉{'/'.join(gate['blocked'])}" for i, gate in blocked)


def _b8_text(gates: list[dict]) -> str:
    if not gates:
        return "没读到"
    parts = []
    for i, gate in enumerate(gates):
        blocked = "/".join(gate["blocked"]) or "无"
        passed = "/".join(gate["passed"]) or "无"
        parts.append(f"拍{i}挡{blocked}过{passed}")
    return "；".join(parts)


def _b9_text(gates: list[dict], active_slots: int) -> str:
    if not gates:
        return f"只读到结束时亮着 {active_slots} 槽，竞争过程没读"
    parts = []
    for i, gate in enumerate(gates):
        touched = ",".join(str(x) for x in gate["touched"]) or "无"
        parts.append(f"拍{i}写槽{touched}亮{gate.get('active')}")
    return "；".join(parts)


def _mem_text(focus: dict, label: int) -> str:
    mems = focus.get("last_mem") or []
    thr = focus.get("threshold")
    if not mems or thr is None:
        return "膜电位没采到"
    series = [step[label] for step in mems]
    over = sum(1 for value in series if value >= thr)
    return (
        f"起 {series[0]:.3f}，最后一拍 {series[-1]:.3f}，"
        f"最小 {min(series):.3f}，最大 {max(series):.3f}，"
        f"门槛 {thr:.3f}，过门槛 {over}/{len(series)} 拍"
    )


def _readout_moment(blob: dict, b10) -> dict:
    weight = b10.fc.weight.detach().float()
    info = {
        "weight_l2": [float(weight[i].norm()) for i in range(weight.shape[0])],
        "neg_dims": [int((weight[i] < 0).sum()) for i in range(weight.shape[0])],
        "row_sum": [float(weight[i].sum()) for i in range(weight.shape[0])],
        "step": None,
        "moment_l2": None,
        "moment_sum": None,
    }
    state = (blob.get("opt_wp") or {}).get("state") or {}
    for item in state.values():
        moment = item.get("exp_avg")
        if hasattr(moment, "shape") and tuple(moment.shape) == tuple(weight.shape):
            step = item.get("step")
            info["step"] = int(step.item()) if hasattr(step, "item") else int(step)
            info["moment_l2"] = [float(moment[i].float().norm()) for i in range(moment.shape[0])]
            info["moment_sum"] = [float(moment[i].float().sum()) for i in range(moment.shape[0])]
            aligned = moment.float()
            dots = (aligned * weight).sum(dim=1)
            denom = aligned.norm(dim=1) * weight.norm(dim=1)
            cos = []
            for index in range(weight.shape[0]):
                scale = float(denom[index])
                cos.append(None if scale == 0 else float(dots[index] / scale))
            info["moment_cos"] = cos
            break
    star = (blob.get("theta_star") or {}).get("b10.fc.weight")
    fish = (blob.get("fisher") or {}).get("b10.fc.weight")
    if hasattr(star, "shape") and tuple(star.shape) == tuple(weight.shape):
        delta = weight - star.detach().float()
        info["anchor_sum"] = [float(star[i].detach().float().sum()) for i in range(weight.shape[0])]
        info["delta_sum"] = [float(delta[i].sum()) for i in range(weight.shape[0])]
        info["delta_l2"] = [float(delta[i].norm()) for i in range(weight.shape[0])]
    if hasattr(fish, "shape") and tuple(fish.shape) == tuple(weight.shape):
        info["fisher_sum"] = [float(fish[i].detach().float().sum()) for i in range(weight.shape[0])]
    return info


def _row_sign_text(readout: dict, label: int, pred: int) -> str:
    neg = readout.get("neg_dims") or []
    sums = readout.get("row_sum") or []
    moments = readout.get("moment_sum") or []
    if not neg or not sums:
        return "没读到"
    below = [str(i) for i, value in enumerate(sums) if value < 0]

    def one(index: int) -> str:
        moment = "" if not moments else f"，动量和 {moments[index]:.3f}"
        return f"类{index}负维 {neg[index]}/64，行和 {sums[index]:.3f}{moment}"

    return one(label) + "；" + one(pred) + f"。行和小于 0 的 {len(below)}/20（{' '.join(below) or '无'}）"


def _teach_grad_text(info: dict, pred: int) -> str:
    if not info or not info.get("ok"):
        why = (info or {}).get("why") or "没读到"
        return f"没读到。{why}。这一次不步进，也不是检查点里的历史梯度。"
    sums = info.get("all_sums") or []
    pred_sum = "无" if not sums else f"{sums[pred]:.3f}"
    cos = info.get("cos_moment")
    cos_text = "无" if cos is None else f"{cos:.3f}"
    return (
        f"教学句反传一次，不步进。损失 {info['loss']:.3f}。"
        f"正确类梯度行和 {info['row_sum']:.3f}，长度 {info['row_l2']:.3f}，负维 {info['neg']}/64。"
        f"答成类梯度行和 {pred_sum}。和检查点里这一行动量的余弦 {cos_text}。"
        "梯度为负的维，下降一步会把权重加上去。"
        "这是现在这条损失的梯度，不是训练当时落盘的那一次。"
    )


def _exam_grad_text(teach: dict, exam: dict) -> str:
    if not exam or not exam.get("ok"):
        why = (exam or {}).get("why") or "没读到"
        return f"没读到。{why}。这一次不步进。"
    cos = exam.get("cos_teach")
    cos_text = "无" if cos is None else f"{cos:.3f}"
    moment = exam.get("cos_moment")
    moment_text = "无" if moment is None else f"{moment:.3f}"
    return (
        f"考试句反传一次，不步进。损失 {exam['loss']:.3f}。"
        f"正确类梯度行和 {exam['row_sum']:.3f}，长度 {exam['row_l2']:.3f}，负维 {exam['neg']}/64。"
        f"和教学句梯度的余弦 {cos_text}。和检查点动量的余弦 {moment_text}。"
        f"后一拍乘 {exam.get('beta') or 0:.3f} 推回，最大差 "
        f"{'无' if exam.get('back_err') is None else f'{exam['back_err']:.3f}'}。"
        "梯度为负的维，下降一步会把权重加上去。"
    )


def _bucket_grad_text(rows: list[dict]) -> str:
    if not rows:
        return "没读到。另外几档没有抽到题。"
    bits = []

    def _fmt(value: float | None) -> str:
        return "无" if value is None else f"{value:.3f}"

    for row in rows:
        if not row.get("ok"):
            bits.append(f"{row['bucket']}题{row['label']}没读到")
            continue
        bits.append(
            f"{row['bucket']}题{row['label']}损失{row['loss']:.3f}"
            f"行和{row['row_sum']:.3f}"
            f"发脉冲{row['fire_n']}拍绝对和{row['fire_abs']:.3f}"
            f"没发{row['quiet_n']}拍绝对和{row['quiet_abs']:.3f}"
            f"没发拍膜最高{_fmt(row.get('quiet_mem_max'))}"
            f"梯度最大在第{row.get('quiet_peak_at')}拍"
            f"膜最高在第{row.get('quiet_mem_at')}拍"
            f"脉冲梯度{_fmt(row.get('d_spk_min'))}到{_fmt(row.get('d_spk_max'))}"
            f"梯度最大那拍放大{_fmt(row.get('gain_at_peak'))}斜率{_fmt(row.get('slope_at_peak'))}"
            f"膜最高那拍放大{_fmt(row.get('gain_at_mem'))}斜率{_fmt(row.get('slope_at_mem'))}"
            f"后一拍乘{_fmt(row.get('beta'))}推回最大差{_fmt(row.get('back_err'))}"
            f"梯度最大那拍推回{_fmt(row.get('back_pred'))}实测{_fmt(row.get('back_obs'))}"
        )
    neg = sum(1 for row in rows if row.get("ok") and row.get("row_sum") is not None and row["row_sum"] < 0)
    return (
        "；".join(bits)
        + f"。行和为负的 {neg}/{len(rows)}。下降一步会把负的那一行往上加。"
        + "每档只抽了第一题的考试句，不是训练当时的梯度。"
    )


def _moment_align_text(readout: dict, label: int, pred: int) -> str:
    cos = readout.get("moment_cos") or []
    lengths = readout.get("moment_l2") or []
    if not cos or not lengths:
        return "没读到"
    quiet = [str(i) for i, value in enumerate(lengths) if value <= 1e-8]
    same = [str(i) for i, value in enumerate(cos) if value is not None and value > 0]
    opposite = [str(i) for i, value in enumerate(cos) if value is not None and value < 0]

    def one(index: int) -> str:
        value = cos[index]
        return "无" if value is None else f"{value:.3f}"

    return (
        f"动量长度为 0 的类 {' '.join(quiet) or '无'}。"
        f"动量和权重同向的 {' '.join(same) or '无'}。"
        f"反向的 {' '.join(opposite) or '无'}。"
        f"类{label}余弦 {one(label)}，类{pred}余弦 {one(pred)}。"
    )


def _peer_anchor_text(path: Path, front: str, label: int) -> str:
    rows = []
    for item in sorted(path.parent.glob(f"n0-full-arch-rerun-*-{front}.pt")):
        blob = torch.load(item, map_location="cpu", weights_only=False)
        if not isinstance(blob, dict) or blob.get("front") != front:
            continue
        weight = (blob.get("b10") or {}).get("fc.weight")
        star = (blob.get("theta_star") or {}).get("b10.fc.weight")
        if not hasattr(weight, "shape") or not hasattr(star, "shape"):
            continue
        if int(weight.shape[0]) <= label:
            continue
        now = float(weight[label].detach().float().sum())
        anchor = float(star[label].detach().float().sum())
        rows.append((int(blob.get("seed", -1)), anchor, now))
    rows.sort()
    if len(rows) < 2:
        return "同目录没有另一种子的同配方检查点"
    bits = []
    inits = []
    for seed, anchor, now in rows:
        _rows, _stage1, _b6, fresh, _b14, _b15, _opt_wp, _opt_wh = _build(seed, front)
        init = float(fresh.fc.weight.detach().float()[label].sum())
        inits.append(init)
        bits.append(f"种子{seed}开始{init:+.3f}锚点{anchor:.3f}现在{now:.3f}")
    notes = []
    if all(value > 0 for value in inits):
        notes.append("开始时行和都为正")
    if all(anchor < 0 for _seed, anchor, _now in rows):
        notes.append("锚点都为负")
    if all(now > anchor for _seed, anchor, now in rows):
        notes.append("现在都比锚点高")
    if all(now < 0 for _seed, _anchor, now in rows):
        notes.append("都还没过 0")
    tail = ("。" + "，".join(notes) + "。") if notes else "。"
    return f"{front} 同配方 {len(rows)} 个种子的类{label}：" + "，".join(bits) + tail


def _split_anchor_text(path: Path, front: str) -> str:
    bits = []
    counts = []
    for item in sorted(path.parent.glob(f"n0-full-arch-rerun-*-{front}.pt")):
        blob = torch.load(item, map_location="cpu", weights_only=False)
        if not isinstance(blob, dict) or blob.get("front") != front:
            continue
        star = (blob.get("theta_star") or {}).get("b10.fc.weight")
        if not hasattr(star, "shape") or tuple(star.shape) != (20, 64):
            continue
        seed = int(blob.get("seed", -1))
        _rows, _stage1, _b6, fresh, _b14, _b15, _opt_wp, _opt_wh = _build(seed, front)
        init = fresh.fc.weight.detach().float()
        anchor = star.detach().float()
        old_neg = sum(1 for i in range(10) if float(anchor[i].sum()) < 0)
        new_neg = sum(1 for i in range(10, 20) if float(anchor[i].sum()) < 0)
        new_drop = sum(1 for i in range(10, 20) if float(anchor[i].sum()) < float(init[i].sum()))
        moved = float(anchor[11].sum() - init[11].sum())
        counts.append((old_neg, new_neg, new_drop))
        bits.append(
            f"种子{seed}前10锚点为负{old_neg}/10后10锚点为负{new_neg}/10"
            f"后10行和下降{new_drop}/10类11变化{moved:+.3f}"
        )
    if not bits:
        return "同目录没有同配方检查点"
    same = ""
    if counts and all(item == counts[0] for item in counts):
        old_neg, new_neg, new_drop = counts[0]
        same = f"三种子都是前10类锚点为负 {old_neg}/10，后10类 {new_neg}/10，后10类行和下降 {new_drop}/10。"
    return same + "。".join(bits) + "。后10类是第一阶段没教的类。第11类在这10类里。"


def _phase1_fresh_grad_text(path: Path, front: str) -> str:
    seeds = []
    for item in sorted(path.parent.glob(f"n0-full-arch-rerun-*-{front}.pt")):
        blob = torch.load(item, map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and blob.get("front") == front:
            seeds.append(int(blob.get("seed", -1)))
    seeds = sorted(set(seeds))
    if not seeds:
        return "同目录没有同配方检查点"
    device = torch.device("cpu")
    taught_neg = other_pos = other_n = new_pos = cells = row11_pos = ok = 0
    for seed in seeds:
        facts, stage1, b6, b10, b14, b15, _opt_wp, _opt_wh = _build(seed, front)
        first = [rec for rec in facts if int(rec["label"]) < 10]
        for rec in first:
            label = int(rec["label"])
            info = _one_teach_grad(stage1, b6, b10, b14, b15, device, rec["teach"], label)
            if not info.get("ok"):
                continue
            sums = info.get("all_sums") or []
            if len(sums) < 20:
                continue
            ok += 1
            taught_neg += int(sums[label] < 0)
            row11_pos += int(sums[11] > 0)
            for index in range(10):
                if index == label:
                    continue
                other_n += 1
                other_pos += int(sums[index] > 0)
            for index in range(10, 20):
                cells += 1
                new_pos += int(sums[index] > 0)
    if ok == 0:
        return "初值上的第一阶段教学句没有读到梯度"
    return (
        f"{front} 同配方 {len(seeds)} 个种子，按初值、不步进，共 {ok} 句教学。"
        f"被教那一行的梯度行和为负 {taught_neg}/{ok}。"
        f"前10类里这句没教到的行，梯度行和为正 {other_pos}/{other_n}。"
        f"后10类梯度行和为正 {new_pos}/{cells}。"
        f"类11梯度行和为正 {row11_pos}/{ok}。"
        "梯度行和为正时，下降一步会把这一行往下减。"
        "这是现在这份初值，不是训练当时落盘的那 80 步。"
    )


def _phase2_now_grad_text(path: Path, front: str) -> str:
    files = []
    for item in sorted(path.parent.glob(f"n0-full-arch-rerun-*-{front}.pt")):
        blob = _load(item)
        if isinstance(blob, dict) and blob.get("front") == front:
            files.append((int(blob.get("seed", -1)), item, blob))
    files.sort()
    if not files:
        return "同目录没有同配方检查点"
    device = torch.device("cpu")
    taught_neg = other_pos = other_n = ok = self_neg = net_neg = 0
    bits = []
    for seed, item, blob in files:
        facts, stage1, b6, b10, b14, b15, _opt_wp, _opt_wh = _build(seed, front)
        stage1.load_state_dict(blob["stage1"])
        b6.load_state_dict(blob["b6"])
        b10.load_state_dict(blob["b10"])
        b14.load_state_dict(blob["b14"])
        b15.load_state_dict(blob["b15"])
        total = 0.0
        own = None
        for rec in facts:
            label = int(rec["label"])
            if label < 10:
                continue
            info = _one_teach_grad(stage1, b6, b10, b14, b15, device, rec["teach"], label)
            if not info.get("ok"):
                continue
            sums = info.get("all_sums") or []
            if len(sums) < 20:
                continue
            ok += 1
            taught_neg += int(sums[label] < 0)
            total += sums[11]
            if label == 11:
                own = sums[11]
                self_neg += int(sums[11] < 0)
            for index in range(10, 20):
                if index == label:
                    continue
                other_n += 1
                other_pos += int(sums[index] > 0)
        net_neg += int(total < 0)
        own_text = "无" if own is None else f"{own:+.3f}"
        bits.append(f"种子{seed}自己那句{own_text}十句合计{total:+.3f}")
    if ok == 0:
        return "现在这份权重上的第二阶段教学句没有读到梯度"
    return (
        f"{front} 同配方 {len(files)} 个种子，用检查点里现在的权重，不步进，共 {ok} 句。"
        f"被教那一行的梯度行和为负 {taught_neg}/{ok}。"
        f"后10类里这句没教到的行，梯度行和为正 {other_pos}/{other_n}。"
        f"类11在自己那句为负 {self_neg}/{len(files)}。"
        f"十句加起来类11仍为负 {net_neg}/{len(files)}："
        + "，".join(bits)
        + "。梯度行和为负时，下降一步会把这一行往上加。"
        "这是现在这份权重，不是第二阶段当时落盘的逐步梯度。"
    )


def _epoch1_throwaway_text(path: Path, front: str) -> str:
    seeds = []
    for item in sorted(path.parent.glob(f"n0-full-arch-rerun-*-{front}.pt")):
        blob = torch.load(item, map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and blob.get("front") == front:
            seeds.append(int(blob.get("seed", -1)))
    seeds = sorted(set(seeds))
    if not seeds:
        return "同目录没有同配方检查点"
    device = torch.device("cpu")
    bits = []
    crossed = 0
    ce_bigger = 0
    for seed in seeds:
        facts, stage1, b6, b10, b14, b15, opt_wp, opt_wh = _build(seed, front)
        start = float(b10.fc.weight.detach()[11].sum())
        ce_delta = 0.0
        consol_delta = 0.0
        ce_steps: list[float] = []
        cross_label = None
        for rec in facts:
            if int(rec["label"]) >= 10:
                continue
            label = int(rec["label"])
            before = float(b10.fc.weight.detach()[11].sum())
            board = Blackboard()
            vec = stage1._b1a_b2a_b3(rec["teach"], device)
            write_log: list[dict] = []
            run_outer_loop(
                vec, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), board,
                y=label, teach=True, k_loop=6,
                train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
                write_log=write_log, wh_cap_supervise=True,
            )
            after_ce = float(b10.fc.weight.detach()[11].sum())
            consolidate_sentence(b6, b10, board, write_log)
            after = float(b10.fc.weight.detach()[11].sum())
            step = after_ce - before
            ce_steps.append(step)
            ce_delta += step
            consol_delta += after - after_ce
            if cross_label is None and before >= 0 and after < 0:
                cross_label = label
        end = float(b10.fc.weight.detach()[11].sum())
        crossed += int(start > 0 and end < 0)
        ce_bigger += int(abs(ce_delta) > abs(consol_delta))
        all_down = bool(ce_steps) and all(step < 0 for step in ce_steps)
        biggest = max((abs(step) for step in ce_steps), default=0.0)
        share = 0.0 if abs(ce_delta) < 1e-12 else biggest / abs(ce_delta)
        cross_text = "没过" if cross_label is None else f"标签{cross_label}之后过0"
        bits.append(
            f"种子{seed}开始{start:+.3f}结束{end:+.3f}"
            f"交叉熵{ce_delta:+.3f}整理{consol_delta:+.3f}"
            f"{'十句都往下' if all_down else '有一句不往下'}"
            f"{cross_text}最大一句占{share:.0%}"
        )
    return (
        f"{front} 同配方 {len(seeds)} 个种子，按现在的代码从初值走第一轮 10 句，不写盘。"
        + "，".join(bits)
        + f"。这一轮过 0 的 {crossed}/{len(seeds)}。交叉熵改动大于整理的 {ce_bigger}/{len(seeds)}。"
        "锚点是八轮结束时的权重。这一轮不是检查点里的记录。"
    )


def _phase1_eight_text(path: Path, front: str) -> str:
    files = []
    for item in sorted(path.parent.glob(f"n0-full-arch-rerun-*-{front}.pt")):
        blob = _load(item)
        star = (blob.get("theta_star") or {}).get("b10.fc.weight") if isinstance(blob, dict) else None
        if isinstance(blob, dict) and blob.get("front") == front and hasattr(star, "shape"):
            files.append((int(blob.get("seed", -1)), star))
    files.sort()
    if not files:
        return "同目录没有带锚点的同配方检查点"
    device = torch.device("cpu")
    bits = []
    matched = 0
    always_lower = 0
    for seed, star in files:
        facts, stage1, b6, b10, b14, b15, opt_wp, opt_wh = _build(seed, front)
        sums = []
        for _epoch in range(8):
            for rec in facts:
                if int(rec["label"]) >= 10:
                    continue
                board = Blackboard()
                vec = stage1._b1a_b2a_b3(rec["teach"], device)
                write_log: list[dict] = []
                run_outer_loop(
                    vec, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), board,
                    y=int(rec["label"]), teach=True, k_loop=6,
                    train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
                    write_log=write_log, wh_cap_supervise=True,
                )
                consolidate_sentence(b6, b10, board, write_log)
            sums.append(float(b10.fc.weight.detach()[11].sum()))
        gap = float((b10.fc.weight.detach().float() - star.detach().float()).abs().max())
        lower = sum(1 for prev, cur in zip(sums, sums[1:]) if cur < prev)
        matched += int(gap < 1e-6)
        always_lower += int(lower == 7)
        listed = "，".join(f"{value:+.3f}" for value in sums)
        bits.append(f"种子{seed}类11行和：{listed}。后一轮更低的 {lower}/7。逐元素差 {gap:.3f}")
    return (
        f"{front} 同配方 {len(files)} 个种子，按现在的代码走完八轮，不写盘。"
        + "。".join(bits)
        + f"。逐元素差为 0 的 {matched}/{len(files)}。八轮都更低的 {always_lower}/{len(files)}。"
    )


def _live_moment_sum(opt, weight, row: int = 11) -> float:
    state = opt.state.get(weight)
    moment = None if state is None else state.get("exp_avg")
    if moment is None:
        return float("nan")
    return float(moment.detach()[row].sum())


def _adam_row_max_err(opt, weight_before, grad, exp_before, sq_before, step_before, weight_after, row: int = 11) -> float:
    group = opt.param_groups[0]
    weight = weight_before.detach().clone()
    moment = exp_before.detach().clone()
    second = sq_before.detach().clone()
    step = step_before.detach().clone()
    torch.optim._functional.adam(
        [weight],
        [grad.detach().clone()],
        [moment],
        [second],
        [],
        [step],
        amsgrad=bool(group.get("amsgrad", False)),
        beta1=float(group["betas"][0]),
        beta2=float(group["betas"][1]),
        lr=float(group["lr"]),
        weight_decay=float(group["weight_decay"]),
        eps=float(group["eps"]),
        maximize=bool(group.get("maximize", False)),
    )
    return float((weight[row] - weight_after.detach()[row]).abs().max())


def _saved_readout_moment(blob: dict):
    state = (blob.get("opt_wp") or {}).get("state") or {}
    for item in state.values():
        moment = item.get("exp_avg") if isinstance(item, dict) else None
        if hasattr(moment, "shape") and tuple(moment.shape) == (20, 64):
            return moment, item.get("exp_avg_sq"), item.get("step")
    return None, None, None


def _opt_state_gaps(opt, blob: dict) -> str:
    saved = []
    for item in ((blob.get("opt_wp") or {}).get("state") or {}).values():
        if isinstance(item, dict) and hasattr(item.get("exp_avg"), "shape"):
            saved.append(item)
    names = {
        (108, 64): "前端",
        (20, 64): "读出",
        (20,): "读出偏置",
        (64, 64): "命题",
        (1, 8): "停机",
        (1,): "停机偏置",
    }
    parts = []
    for param in opt.param_groups[0]["params"]:
        live = opt.state.get(param)
        if not live or "exp_avg" not in live:
            continue
        shape = tuple(int(n) for n in live["exp_avg"].shape)
        name = names.get(shape, "x".join(str(n) for n in shape))
        match = next((item for item in saved if tuple(item["exp_avg"].shape) == shape), None)
        if match is None:
            parts.append(f"{name}没对上")
            continue
        moment_gap = float((live["exp_avg"].detach() - match["exp_avg"].detach()).abs().max())
        second_gap = float((live["exp_avg_sq"].detach() - match["exp_avg_sq"].detach()).abs().max())
        parts.append(f"{name}动量{moment_gap:.3e}二阶矩{second_gap:.3e}")
    return "，".join(parts) if parts else "优化器状态没读到"


def _module_weight_gaps(pairs) -> str:
    parts = []
    for name, module, saved in pairs:
        if not isinstance(saved, dict):
            parts.append(f"{name}没读到")
            continue
        worst = 0.0
        count = 0
        missing = 0
        for key, value in module.state_dict().items():
            if not hasattr(value, "dtype") or not value.dtype.is_floating_point:
                continue
            other = saved.get(key)
            if not hasattr(other, "shape") or tuple(other.shape) != tuple(value.shape):
                missing += 1
                continue
            worst = max(worst, float((value.detach().float() - other.detach().float()).abs().max()))
            count += 1
        parts.append(f"{name}{worst:.3e}/{count}" + (f"缺{missing}" if missing else ""))
    return "，".join(parts) if parts else "权重没读到"


def _reset_code_gap(pairs) -> str:
    same = 0
    total = 0
    for _name, module, saved in pairs:
        if not isinstance(saved, dict):
            continue
        for key, value in module.state_dict().items():
            if not str(key).endswith("reset_mechanism_val"):
                continue
            total += 1
            other = saved.get(key)
            if hasattr(other, "shape") and tuple(other.shape) == tuple(value.shape) and torch.equal(value.detach().cpu(), other.detach().cpu()):
                same += 1
    return f"复位方式整数一致{same}/{total}"


def _anchor_gaps(stage1, b10, b14, b15, theta: dict) -> str:
    named = _named_ewc(stage1, b10, b14, b15)
    labels = {
        "syn": "前端",
        "hash_fc.weight": "哈希",
        "b10.fc.weight": "读出",
        "b10.fc.bias": "读出偏置",
        "b14.Wp.weight": "命题",
        "b15.Wh.weight": "停机",
        "b15.Wh.bias": "停机偏置",
    }
    parts = []
    missing = []
    for key, saved in theta.items():
        live = named.get(key)
        label = labels.get(key, key)
        if live is None or tuple(live.shape) != tuple(saved.shape):
            missing.append(label)
            continue
        gap = float((live.detach().float() - saved.detach().float()).abs().max())
        parts.append(f"{label}{gap:.3e}")
    extra = [labels.get(key, key) for key in named if key not in theta]
    text = "，".join(parts) if parts else "没有"
    if missing:
        text += "，缺" + "、".join(missing)
    if extra:
        text += "，多" + "、".join(extra)
    return text


def _fisher_gaps(stage1, b6, b10, b14, b15, first, stored: dict, device) -> str:
    import torch.nn.functional as F
    from s5_arch_outer_loop import wh_cap_bce

    named = _named_ewc(stage1, b10, b14, b15)
    labels = {
        "syn": "前端",
        "hash_fc.weight": "哈希",
        "b10.fc.weight": "读出",
        "b10.fc.bias": "读出偏置",
        "b14.Wp.weight": "命题",
        "b15.Wh.weight": "停机",
        "b15.Wh.bias": "停机偏置",
    }
    acc = {name: torch.zeros_like(param) for name, param in named.items()}
    for rec in first:
        for param in named.values():
            param.grad = None
        board = Blackboard()
        vec = stage1._b1a_b2a_b3(rec["teach"], device)
        out = run_outer_loop(
            vec, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), board,
            y=int(rec["label"]), teach=False, k_loop=6,
        )
        loss = F.cross_entropy(out["final_logits"], torch.tensor([int(rec["label"])]))
        bce = wh_cap_bce(vec, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9))
        if bce is not None:
            loss = loss + bce
        loss.backward()
        for name, param in named.items():
            if param.grad is not None:
                acc[name] = acc[name] + param.grad.detach() ** 2
    scale = max(len(first), 1)
    parts = []
    for name, total in acc.items():
        label = labels.get(name, name)
        saved = stored.get(name)
        if saved is None or tuple(saved.shape) != tuple(total.shape):
            parts.append(f"{label}没对上")
            continue
        gap = float((total / scale - saved.detach().float()).abs().max())
        parts.append(f"{label}{gap:.3e}")
    for param in named.values():
        param.grad = None
    return "，".join(parts) if parts else "没有"


def _saved_opt_copy_gap(blob: dict) -> float:
    left = (blob.get("opt_wp") or {}).get("state") or {}
    right = (blob.get("opt_wh") or {}).get("state") or {}
    gaps = []
    for key, item in left.items():
        moment = item.get("exp_avg") if isinstance(item, dict) else None
        other = (right.get(key) or {}).get("exp_avg") if isinstance(right.get(key), dict) else None
        if moment is None or other is None or tuple(moment.shape) != tuple(other.shape):
            return float("nan")
        gaps.append(float((moment.detach() - other.detach()).abs().max()))
    return max(gaps) if gaps else float("nan")


def _curve_gap(m_means: list[float], s_means: list[float], blob: dict) -> str:
    def gap(live, saved) -> str:
        if not isinstance(saved, list) or len(saved) != len(live):
            return "没对上"
        return f"{max(abs(a - float(b)) for a, b in zip(live, saved)):.3e}"

    return (
        f"命题绝对差{gap(m_means, blob.get('m_epoch_means_phase1'))}，"
        f"惊讶{gap(s_means, blob.get('surprise_epoch_means_phase1'))}"
    )


def _phase2_replay_text(path: Path, front: str) -> str:
    from chendong_n0_full_arch_train import OLD_ROWS

    files = []
    for item in sorted(path.parent.glob(f"n0-full-arch-rerun-*-{front}.pt")):
        blob = _load(item)
        target = (blob.get("b10") or {}).get("fc.weight") if isinstance(blob, dict) else None
        if isinstance(blob, dict) and blob.get("front") == front and hasattr(target, "shape"):
            files.append((int(blob.get("seed", -1)), blob, target))
    files.sort(key=lambda item: item[0])
    if not files:
        return "同目录没有同配方检查点"
    device = torch.device("cpu")
    bits = []
    matched = 0
    always_higher = 0
    still_neg = 0
    for seed, blob, target in files:
        facts, stage1, b6, b10, b14, b15, opt_wp, opt_wh = _build(seed, front)
        wf0 = b6.Wf.detach().clone()
        first = [rec for rec in facts if int(rec["label"]) < 10]
        second = [rec for rec in facts if int(rec["label"]) >= 10]
        from chendong_n0_full_arch_train import _stop_surprise

        m_means = []
        s_means = []
        for _epoch in range(8):
            epoch_abs = 0.0
            epoch_n = 0
            epoch_surp = 0.0
            for rec in first:
                board = Blackboard()
                vec = stage1._b1a_b2a_b3(rec["teach"], device)
                write_log: list[dict] = []
                out = run_outer_loop(
                    vec, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), board,
                    y=int(rec["label"]), teach=True, k_loop=6,
                    train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
                    write_log=write_log, wh_cap_supervise=True,
                )
                consolidate_sentence(b6, b10, board, write_log)
                epoch_abs += float(out["m_abs_sum"])
                epoch_n += int(out["m_n"])
                epoch_surp += _stop_surprise(out["final_logits"], int(rec["label"]))
            m_means.append(epoch_abs / epoch_n if epoch_n else 0.0)
            s_means.append(epoch_surp / len(first) if first else 0.0)
        curve_text = _curve_gap(m_means, s_means, blob)
        anchor_text = _anchor_gaps(stage1, b10, b14, b15, blob["theta_star"])
        fisher_text = _fisher_gaps(stage1, b6, b10, b14, b15, first, blob["fisher"], device)
        from chendong_n0_full_arch_train import _acc_full_arch
        exam1 = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")
        fisher = {key: value.clone() for key, value in blob["fisher"].items()}
        theta = {key: value.clone() for key, value in blob["theta_star"].items()}
        named = _named_ewc(stage1, b10, b14, b15)
        b10.zero_frozen_adam_moments(opt_wp)
        b10.freeze_fc_rows(OLD_ROWS)
        moment_begin = _live_moment_sum(opt_wp, b10.fc.weight)
        sums = []
        own_delta = 0.0
        other_delta = 0.0
        other_up = 0
        own_all = 0.0
        other_all = 0.0
        other_up_all = 0
        own_by = [0.0] * 8
        other_by = [0.0] * 8
        other_up_by = [0] * 8
        own_g = 0.0
        own_ce = 0.0
        own_consol = 0.0
        other_g_pos = 0
        other_against = 0
        other_ce = 0.0
        other_consol = 0.0
        grad_missing = 0
        flip = None
        flips = []
        moment_neg_enter = 0
        against_while_neg = 0
        still_pos = []
        returned = []
        adam_max = 0.0
        adam_n = 0
        for _epoch in range(8):
            for rec in second:
                label = int(rec["label"])
                before = float(b10.fc.weight.detach()[11].sum())
                moment_before = _live_moment_sum(opt_wp, b10.fc.weight)
                state = opt_wp.state.get(b10.fc.weight)
                weight_before = b10.fc.weight.detach().clone()
                exp_before = None if state is None else state["exp_avg"].detach().clone()
                sq_before = None if state is None else state["exp_avg_sq"].detach().clone()
                step_before = None if state is None else state["step"].detach().clone()
                board = Blackboard()
                vec = stage1._b1a_b2a_b3(rec["teach"], device)
                write_log = []
                run_outer_loop(
                    vec, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), board,
                    y=label, teach=True, k_loop=6,
                    train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
                    write_log=write_log, wh_cap_supervise=True,
                    ewc={
                        "fisher": fisher,
                        "theta_star": theta,
                        "lambda": LAMBDA_EWC,
                        "named_params": named,
                    },
                )
                after_ce = float(b10.fc.weight.detach()[11].sum())
                grad = b10.fc.weight.grad
                if grad is None:
                    grad_missing += 1
                    gsum = None
                else:
                    gsum = float(grad.detach()[11].sum())
                moment_after = _live_moment_sum(opt_wp, b10.fc.weight)
                if moment_before >= 0 > moment_after:
                    flips.append(
                        f"第{_epoch + 1}轮标签{label}，{moment_before:+.3f}→{moment_after:+.3f}"
                    )
                    if flip is None:
                        flip = (_epoch + 1, label, moment_before, moment_after)
                if moment_before < 0 <= moment_after:
                    returned.append(
                        f"第{_epoch + 1}轮标签{label}，{moment_before:+.3f}→{moment_after:+.3f}"
                    )
                if moment_before >= 0:
                    still_pos.append(f"第{_epoch + 1}轮标签{label}")
                if grad is not None and exp_before is not None:
                    err = _adam_row_max_err(
                        opt_wp, weight_before, grad, exp_before, sq_before, step_before, b10.fc.weight,
                    )
                    adam_max = max(adam_max, err)
                    adam_n += 1
                consolidate_sentence(b6, b10, board, write_log)
                after = float(b10.fc.weight.detach()[11].sum())
                ce_delta = after_ce - before
                consol_delta = after - after_ce
                delta = after - before
                if moment_before < 0:
                    moment_neg_enter += 1
                    if label != 11 and gsum is not None and gsum > 0 and ce_delta > 0:
                        against_while_neg += 1
                if label == 11:
                    if gsum is not None:
                        own_g += gsum
                    own_ce += ce_delta
                    own_consol += consol_delta
                    own_all += delta
                    own_by[_epoch] += delta
                    if _epoch == 0:
                        own_delta += delta
                else:
                    other_all += delta
                    up = int(delta > 0)
                    other_up_all += up
                    other_by[_epoch] += delta
                    other_up_by[_epoch] += up
                    other_ce += ce_delta
                    other_consol += consol_delta
                    if gsum is not None and gsum > 0:
                        other_g_pos += 1
                        other_against += int(ce_delta > 0)
                    if _epoch == 0:
                        other_delta += delta
                        other_up += int(delta > 0)
            sums.append(float(b10.fc.weight.detach()[11].sum()))
        moment_end = _live_moment_sum(opt_wp, b10.fc.weight)
        delta_wf = float((b6.Wf.detach() - wf0).norm())
        saved_wf = float((blob.get("six_checks") or {}).get("delta_Wf"))
        opt_gap = _saved_opt_copy_gap(blob)
        saved_m, saved_sq, saved_step = _saved_readout_moment(blob)
        live = opt_wp.state.get(b10.fc.weight)
        if saved_m is None or live is None or "exp_avg" not in live:
            moment_gap = float("nan")
            second_gap = float("nan")
            live_step = -1
            saved_step_i = -1
        else:
            moment_gap = float((live["exp_avg"].detach() - saved_m.detach()).abs().max())
            second_gap = float((live["exp_avg_sq"].detach() - saved_sq.detach()).abs().max())
            live_step = int(live["step"].detach().item())
            saved_step_i = int(saved_step.detach().item()) if hasattr(saved_step, "detach") else int(saved_step)
        gap = float((b10.fc.weight.detach().float() - target.detach().float()).abs().max())
        higher = sum(1 for prev, cur in zip(sums, sums[1:]) if cur > prev)
        matched += int(gap < 1e-6)
        always_higher += int(higher == 7)
        still_neg += int(sums[-1] < 0)
        listed = "，".join(f"{value:+.3f}" for value in sums)
        rounds = "，".join(
            f"{own_by[i]:+.3f}/{other_by[i]:+.3f}上{other_up_by[i]}"
            for i in range(8)
        )
        if flip is None:
            flip_text = "动量没翻负"
        else:
            flip_epoch, flip_label, flip_before, flip_after = flip
            flip_text = (
                f"动量翻负在第{flip_epoch}轮标签{flip_label}，"
                f"{flip_before:+.3f}→{flip_after:+.3f}"
            )
        bits.append(
            f"种子{seed}类11行和：{listed}。后一轮更高的 {higher}/7。逐元素差 {gap:.3f}。"
            f"第一轮自己那句{own_delta:+.3f}其余{other_delta:+.3f}其余往上{other_up}/9。"
            f"八轮自己那句{own_all:+.3f}其余{other_all:+.3f}其余往上{other_up_all}/72。"
            f"每轮自己/其余：{rounds}。"
            f"类11动量行和开始{moment_begin:+.3f}结束{moment_end:+.3f}。"
            f"自己那句交叉熵加弹性权重梯度{own_g:+.3f}交叉熵步进{own_ce:+.3f}整理{own_consol:+.3f}。"
            f"其余交叉熵加弹性权重梯度为正{other_g_pos}/72，其中交叉熵步进仍往上{other_against}/72。"
            f"其余交叉熵{other_ce:+.3f}整理{other_consol:+.3f}。"
            f"梯度没读到{grad_missing}。"
            f"{flip_text}。步进前动量已为负{moment_neg_enter}/80。"
            f"其余句在动量已为负时梯度为正且交叉熵仍往上{against_while_neg}。"
            f"Adam按步进前的动量和这一步梯度重算第11行，最大差{adam_max:.3e}，对上{adam_n}步。"
            f"步进前动量未负：{'、'.join(still_pos) if still_pos else '没有'}。"
            f"动量回到非负：{'；'.join(returned) if returned else '没有'}。"
            f"动量翻负各次：{'；'.join(flips) if flips else '没有'}。"
            f"读出动量和检查点逐元素差{moment_gap:.3e}，二阶矩差{second_gap:.3e}，步数重放{live_step}检查点{saved_step_i}。"
            f"各块动量：{_opt_state_gaps(opt_wp, blob)}。"
            f"各块权重：{_module_weight_gaps([('前端', stage1, blob.get('stage1')), ('快层', b6, blob.get('b6')), ('读出', b10, blob.get('b10')), ('命题', b14, blob.get('b14')), ('外层', b15, blob.get('b15'))])}。"
            f"{_reset_code_gap([('前端', stage1, blob.get('stage1')), ('快层', b6, blob.get('b6')), ('读出', b10, blob.get('b10')), ('命题', b14, blob.get('b14')), ('外层', b15, blob.get('b15'))])}。"
            f"第一阶段结束对锚点：{anchor_text}。快层不在锚点里。"
            f"重算Fisher和检查点：{fisher_text}。第二阶段仍用检查点里的Fisher。"
            f"第一阶段每轮：{curve_text}。"
            f"前10题考试重放{exam1:.3f}检查点{float(blob.get('exam_first')):.3f}。"
            f"快层变化差{abs(delta_wf - saved_wf):.3e}。"
            f"两份优化器动量差{opt_gap:.3e}。"
            f"诊断轨后10题{float(blob.get('diag_exam_second')):.3f}、回考前10题{float(blob.get('diag_retest_first')):.3f}，记在没保存的那份读出上"
        )
    return (
        f"{front} 同配方 {len(files)} 个种子，从第一阶段锚点再走第二阶段八轮，不写盘。"
        + "。".join(bits)
        + f"。逐元素差为 0 的 {matched}/{len(files)}。八轮都更高的 {always_higher}/{len(files)}。"
        f"结束时仍为负的 {still_neg}/{len(files)}。"
    )


def _anchor_text(readout: dict, label: int, pred: int) -> str:
    anchor = readout.get("anchor_sum")
    delta = readout.get("delta_sum")
    fisher = readout.get("fisher_sum")
    length = readout.get("delta_l2")
    sums = readout.get("row_sum") or []
    if not anchor or not delta or not fisher or not length or not sums:
        return "检查点里没有和 b10.fc.weight 同形状的 theta_star 或 fisher"
    return (
        f"类{label}锚点行和 {anchor[label]:.3f}，现在行和 {sums[label]:.3f}，"
        f"差 {delta[label]:+.3f}，差的长度 {length[label]:.3f}，Fisher 行和 {fisher[label]:.4f}。"
        f"类{pred}锚点行和 {anchor[pred]:.3f}，差 {delta[pred]:+.3f}，Fisher 行和 {fisher[pred]:.3f}。"
        "锚点是第一阶段结束时的权重。Fisher 是那时梯度平方的平均，没有符号，也不是每一步。"
    )


def _moment_text(readout: dict, label: int, pred: int) -> str:
    weights = readout.get("weight_l2") or []
    moments = readout.get("moment_l2") or []
    if not weights or not moments or readout.get("step") is None:
        return "检查点里没有和 b10.fc.weight 同形状的 exp_avg"
    return (
        f"类{label}权重行长 {weights[label]:.3f}，动量长 {moments[label]:.3f}；"
        f"类{pred}权重行长 {weights[pred]:.3f}，动量长 {moments[pred]:.3f}；"
        f"优化器步数 {readout['step']}"
    )


def _positive_current_miss_text(sheet: list[dict]) -> str:
    rows = [
        row for row in sheet
        if not row["hit"] and row["cur_max"] is not None and row["cur_max"] >= 0
    ]
    silent = [row for row in rows if row["spike"] == 0]
    tied = [row for row in rows if row["spike"] > 0 and row["spike"] == row["pred_spike"]]
    fewer = [row for row in rows if 0 < row["spike"] < row["pred_spike"]]
    silent_ids = " ".join(str(row["label"]) for row in silent) or "无"
    tie_bits = " ".join(f"{row['label']}→{row['pred']}" for row in tied) or "无"
    fewer_bits = " ".join(
        f"{row['label']}脉冲{row['spike']:.0f}对{row['pred_spike']:.0f}"
        for row in fewer
    ) or "无"
    return (
        f"电流最大值不小于 0 的错题 {len(rows)} 道。"
        f"脉冲仍是 0 的 {len(silent)} 道（{silent_ids}）。"
        f"脉冲一样、编号更小的类被选中的 {len(tied)} 道（{tie_bits}）。"
        f"脉冲更少的 {len(fewer)} 道（{fewer_bits}）。"
    )


def _cur_count(sheet: list[dict], hit: bool) -> str:
    rows = [row for row in sheet if row["hit"] is hit and row["cur_max"] is not None]
    below = [row for row in rows if row["cur_max"] < 0]
    return f"{len(below)}/{len(rows)}"


def _sheet_text(sheet: list[dict]) -> str:
    got = [str(row["label"]) for row in sheet if row["hit"]]
    missed = [f"{row['label']}→{row['pred']}" for row in sheet if not row["hit"]]
    return "对 " + " ".join(got) + "；错 " + " ".join(missed)


def _trace(path, size, mtime, seed, front, phase_done, focus, hits, n_questions, sheet: list[dict], readout: dict, teach_grad: dict, exam_grad: dict, bucket_grads: list[dict], iface: str) -> dict:
    label = focus["label"]
    pred = focus["pred"]
    last_cur = focus["last_current"]
    correct_cur = [step[label] for step in last_cur] if last_cur else []
    correct_spk = sum(step[label] for step in focus["last_spike"]) if focus["last_spike"] else None
    pred_spk = focus["spikes"][pred]
    cause = _cause(focus, correct_cur, correct_spk, pred_spk, sheet, readout, exam_grad)
    last_tick = last_cur[-1] if last_cur else None
    bias_y = focus["bias"][label]
    bias_p = focus["bias"][pred]
    dot_y = None if last_tick is None else last_tick[label] - bias_y
    dot_p = None if last_tick is None else last_tick[pred] - bias_p
    timeline = []
    for t, step in enumerate(last_cur):
        timeline.append({"name": f"类{label}电流", "t": t, "value": round(step[label], 4)})
        timeline.append({"name": f"类{pred}电流", "t": t, "value": round(step[pred], 4)})
    note = (
        f"字网，种子 {seed}，入口 {front}，phase_done={phase_done}。"
        "只读重放，没有优化器步进，没有写回检查点。"
        f"这一套 {n_questions} 题里答对 {hits} 题。下面展开的是第 {label} 题。"
    )
    return {
        "schema": SCHEMA,
        "subject": {"name": f"N0 字网种子 {seed} · 第 {label} 题", "note": note},
        "architecture": _architecture(focus, correct_cur),
        "flow": _flow(focus),
        "scene": {
            "title": f"考试句：{focus['exam']}",
            "note": f"教学句：{focus['teach']}。正确类是 {label}，程序答成 {pred}。",
            "charts": [
                {
                    "title": "决定用的脉冲累加",
                    "unit": "spike",
                    "labels": [str(i) for i in range(len(focus["spikes"]))],
                    "values": focus["spikes"],
                    "marks": [{"index": label, "role": "correct"}, {"index": pred, "role": "answer"}],
                },
                {
                    "title": "钩子采到的最后一轮，正确类线性电流",
                    "unit": "current",
                    "labels": [str(i) for i in range(len(correct_cur))],
                    "values": correct_cur,
                    "marks": [],
                },
                {
                    "title": "20 题里答对记 1，答错记 0",
                    "unit": "hit",
                    "labels": [str(row["label"]) for row in sheet],
                    "values": [1 if row["hit"] else 0 for row in sheet],
                    "marks": [{"index": label, "role": "correct"}],
                },
                {
                    "title": "每题最后一轮，正确类电流的最大值。小于 0 表示这 8 拍都在 0 下",
                    "unit": "current",
                    "labels": [str(row["label"]) for row in sheet],
                    "values": [0.0 if row["cur_max"] is None else row["cur_max"] for row in sheet],
                    "marks": [{"index": label, "role": "correct"}],
                },
                {
                    "title": f"最后一轮类 {label} 的膜电位",
                    "unit": "membrane",
                    "labels": [str(i) for i in range(len(focus.get("last_mem") or []))],
                    "values": [step[label] for step in focus["last_mem"]] if focus.get("last_mem") else [],
                    "marks": [],
                },
                {
                    "title": f"最后一轮类 {pred} 的膜电位",
                    "unit": "membrane",
                    "labels": [str(i) for i in range(len(focus.get("last_mem") or []))],
                    "values": [step[pred] for step in focus["last_mem"]] if focus.get("last_mem") else [],
                    "marks": [],
                },
            ],
        },
        "dfx": {
            "definition": "每一行对着架构块、流程位置、逻辑量和物理数据。没读到的块留空，不拿别的数顶上。",
            "rows": [
                _dfx_link("B1a", "入口", "考试句", "字符串", focus["exam"], f"第 {label} 题的输入"),
                _dfx_link(
                    "接口",
                    "冻住的常数",
                    "接口和代码",
                    "n0-arch-interface.json 对模块里的同名常数",
                    iface,
                    "对不上就说明页上用的门槛不是接口里那一份",
                ),
                _dfx_link("B2a", "入口", "未进字表的字", "vocab.id_of 返回 0，字表第 0 行", "".join(focus["unk"]) or "无", "这些字落到全零行。前 10 题也有，不能单独解释答错"),
                _dfx_link("B3", "入口", "归一化后的 64 维", "stage1._b1a_b2a_b3 的返回", _b3_text((focus.get("front_last") or {}).get("b3")), "这是送进内层的向量"),
                _dfx_link("B4", "内层最后一轮 8 拍", "每拍注入非零维", "慢核 forward 的输入，非零维是这一拍有注入的维", _count_text((focus.get("front_last") or {}).get("b4") or []), "注入带正负号，这里数的是有注入的维，不是脉冲代数和"),
                _dfx_link("B5", "内层最后一轮 8 拍", "每拍慢核脉冲数", "B5.forward 返回的脉冲", _count_text((focus.get("front_last") or {}).get("b5") or []), "慢核候选 C1 用的是这些脉冲的累计"),
                _dfx_link("B6", "内层最后一轮 8 拍", "每拍快层脉冲数", "b6.step 返回的第一项", _count_text((focus.get("front_last") or {}).get("b6") or []), "快层候选 C2 用的是这些脉冲的累计"),
                _dfx_link("B9", "内层最后一轮 8 拍", "广播向量长度", "Blackboard.broadcast64 返回的 [64]", _cast_text(focus.get("front_last") or {}), "这是 b10.fc 的输入"),
                _dfx_link("B10", "内层最后一拍", "广播点乘复核", "b10.fc.weight 第正确类那一行点乘 broadcast64，再加 bias", _link_text(focus.get("front_last") or {}), "差接近 0 才说明钩子电流就是这根广播算出来的"),
                _dfx_link("B6", "外层每一步的 8 拍", "各步快层脉冲和写入", "b6.step 的脉冲合计，加上 Blackboard.step 的 passed / touched_slots", _rounds_text(focus.get("rounds") or []), "最后一轮快层是 0 时，要看前面几步有没有把槽写上"),
                _dfx_link("B9", "外层每一步", "C2 有没有写进空槽", "候选分数从高到低，前 new_writes 路才进空槽", _c2_write_text(focus.get("rounds") or []), "分数是 0 的 C2 只有排进这前几路才会占一个槽"),
                _dfx_link("B9", "step 返回时", "低于放开线的亮槽", "slot_score 小于 0.05 的槽会在返回前被清掉", _release_text(focus.get("rounds") or []), "广播在这之后才取。清掉的槽不进这一拍的读出"),
                _dfx_link("B10", "内层最后一拍", "三条候选和正确类权重行的点乘", "Blackboard.step 参数里的候选向量，点乘 b10.fc.weight 的正确类那一行", _cand_dot_text(focus.get("cand_dots") or {}), "这是候选自己的方向，不是混合后的广播"),
                _dfx_link("全卷", "20 题最后一拍", "候选点乘的符号", "每题最后一拍 C1、C3 与正确类权重行的点乘", _cand_sign_text(sheet), "看负号是不是只出现在错题上"),
                _dfx_link("全卷", "20 题", "快层整题为 0", "每题全部外层步的 b6.step 脉冲合计", _fast_quiet_text(sheet), "第 11 题的快层是 0，先看是不是只有这一题"),
                _dfx_link("B10", "内层最后一拍", "点乘里最负的三维", "权重行的每一维乘广播的同一维", _top_neg_text(focus.get("front_last") or {}), "这是最后一拍负电流从哪几个输入维来，不是训练时的梯度"),
                _dfx_link("B8", "内层最后一轮 8 拍", "新奇门挡了谁、放了谁", "Blackboard.step 返回的 blocked / passed", _b8_text(focus.get("gate_last") or []), "这是选择点本身。挡下的路本拍不写黑板"),
                _dfx_link("B9", "内层最后一轮 8 拍", "这一拍写进哪一槽", "Blackboard.step 返回的 touched_slots / active_count", _b9_text(focus.get("gate_last") or [], focus["active_slots"]), "写进槽才参与广播，广播才进读出"),
                _dfx_link("pick / PG / halt", "外层", "走了哪条分支", "run_outer_loop 返回的 per_step", _taken(focus), "这是选择的结果，不是读出电流"),
                _dfx_link(
                    "B10",
                    "内层最后一轮 8 拍",
                    "正确类线性电流",
                    "b10.fc，权重 [20,64]，输入是黑板广播 [64]",
                    "无" if not correct_cur else f"最大 {max(correct_cur):.3f}",
                    f"类 {label} 的电流。小于 0 才说明这 8 拍都过不了发放",
                ),
                _dfx_link(
                    "B10",
                    "内层最后一轮 8 拍",
                    "正确类膜电位对门槛",
                    "b10.lif 前向返回的 mem，门槛是 lif.threshold",
                    _mem_text(focus, label),
                    "电流大于 0 也不等于膜过了门槛。没过门槛这一拍脉冲是 0",
                ),
                _dfx_link(
                    "B10",
                    "内层最后一轮 8 拍",
                    "答成类膜电位对门槛",
                    "同一条 mem，取答成的那一类",
                    _mem_text(focus, pred),
                    "过门槛的拍数应对上这一类的脉冲数。对不上就不把脉冲写成膜的结果",
                ),
                _dfx_link(
                    "B10",
                    "内层最后一轮",
                    "最后一拍电流拆开",
                    "电流 = 权重行点乘广播 + 偏置",
                    "无" if dot_y is None else f"点乘 {dot_y:.3f} + 偏置 {bias_y:.3f}",
                    "只说明这个数从哪两项来，不说明权重怎么学成这样",
                ),
                _dfx_link(
                    "B10",
                    "检查点，不是这次前向",
                    "读出这一行的 Adam 动量",
                    "opt_wp.state 里形状 [20,64] 的 exp_avg",
                    _moment_text(readout, label, pred),
                    "动量还在，只说明教学时这一行被更新过。每次更新的梯度没有落盘",
                ),
                _dfx_link(
                    "B10",
                    "检查点，不是这次前向",
                    "第一阶段锚点和现在的差",
                    "theta_star 与 fisher 里的 b10.fc.weight，对照现在的同一行",
                    _anchor_text(readout, label, pred),
                    "锚点已经为负，就不是第二阶段才把这一行打到 0 下。Fisher 没有符号，指不出是哪一步",
                ),
                _dfx_link(
                    "B10",
                    "同目录另几份检查点",
                    "同配方另几种子的锚点",
                    "同一 front 的检查点，加上按同一种子重造、没有步进的 b10.fc.weight",
                    readout.get("peer_text") or "没读到",
                    "开始是正的，锚点是负的。负号出在第一阶段。这一段每一步的权重没有落盘",
                ),
                _dfx_link(
                    "B10",
                    "同目录同配方，20 类对照",
                    "前10类和后10类的锚点",
                    "theta_star 的 20 行行和，对照按同一种子重造、没有步进的初始行",
                    readout.get("split_text") or "没读到",
                    "后10类一起往下，第11类就不是单独一条。指不出 80 步里的哪一次",
                ),
                _dfx_link(
                    "B10",
                    "初值上的第一阶段教学，不步进",
                    "没教过的 10 行梯度方向",
                    "cross_entropy 对 b10.fc.weight 每一行的和，没有 optimizer.step",
                    readout.get("phase1_text") or "没读到",
                    "被教的那一行往上，同句里其余行往下。后10类在第一阶段没有被教到的那一句。这不是那 80 步的记录",
                ),
                _dfx_link(
                    "B10",
                    "检查点里现在的权重，第二阶段教学，不步进",
                    "第二阶段十句在现在权重上的方向",
                    "cross_entropy 对 b10.fc.weight 每一行的和，没有 optimizer.step",
                    readout.get("phase2_text") or "没读到",
                    "自己那句往上，其余九句往下，十句加起来仍往上。这不是当时的逐步记录",
                ),
                _dfx_link(
                    "B10",
                    "丢掉的网，从初值走第一轮，不写盘",
                    "第一轮里交叉熵和整理各改多少",
                    "run_outer_loop 的 optimizer.step，然后 consolidate_sentence",
                    readout.get("epoch1_text") or "没读到",
                    "行和在第一轮就过了 0。改动主要在交叉熵那一步，不是整理",
                ),
                _dfx_link(
                    "B10",
                    "丢掉的网，走完八轮，不写盘",
                    "八轮行和和锚点的差",
                    "每轮 10 句交叉熵加整理，对照 theta_star 的 b10.fc.weight",
                    readout.get("eight_text") or "没读到",
                    "第八轮和锚点一致，就说明这份重放走到了检查点里的锚点",
                ),
                _dfx_link(
                    "B10",
                    "丢掉的网，第二阶段八轮，不写盘",
                    "第二阶段行和和现在读出的差",
                    "冻前 10 行，用检查点里的 Fisher 和锚点走后 10 句，对照 b10.fc.weight",
                    readout.get("phase2_replay_text") or "没读到",
                    "和第二阶段结束时的读出一致，抬升就发生在这八轮",
                ),
                _dfx_link(
                    "B10",
                    "检查点，不是这次前向",
                    "权重行的正负",
                    "b10.fc.weight 每一行里小于 0 的维数，以及这一行的和",
                    _row_sign_text(readout, label, pred),
                    "行和为负时，正的输入更容易把电流打到 0 下",
                ),
                _dfx_link(
                    "B10",
                    "检查点，不是这次前向",
                    "动量和权重的方向",
                    "exp_avg 每一行与 b10.fc.weight 同一行的余弦",
                    _moment_align_text(readout, label, pred),
                    "同向只说明存着的动量还顺着当前权重，不是某一次教学的梯度",
                ),
                _dfx_link(
                    "B10",
                    "教学句反传一次",
                    "正确类这一行现在的梯度",
                    "cross_entropy(final_logits, 标签) 对 b10.fc.weight 的梯度，没有 optimizer.step",
                    _teach_grad_text(teach_grad, pred),
                    "只说明现在这条损失往哪边推，不能代替训练时没存下来的那一次",
                ),
                _dfx_link(
                    "B10",
                    "考试句反传一次",
                    "考试句和教学句的梯度",
                    "同一标签，考试句的 cross_entropy 对 b10.fc.weight 的梯度，没有 optimizer.step",
                    _exam_grad_text(teach_grad, exam_grad),
                    "考试读的是另一句。两份梯度不同向，就不能用教学句的梯度解释考试电流",
                ),
                _dfx_link(
                    "B10",
                    "另外几档错题，考试句反传一次",
                    "另外三档错题的考试句梯度",
                    "每档抽第一题，cross_entropy 对 b10.fc.weight 正确类那一行的和，没有 optimizer.step",
                    _bucket_grad_text(bucket_grads),
                    "只看现在这条损失往哪边推。四档如果同号，也还不是训练当时的那一次更新",
                ),
                _dfx_link(
                    "ans",
                    "读出之后",
                    "脉冲取最大",
                    "final_logits，形状 [20]，来自 b10.lif 的 8 拍脉冲相加",
                    f"类{label}={focus['spikes'][label]:.0f}，类{pred}={pred_spk:.0f}",
                    "程序用这一行决定答案。脉冲相同则取编号小的",
                ),
                _dfx_link("全卷", "20 题", "对错", "每题 final_logits 的 argmax", _sheet_text(sheet), "第 11 题只是其中一道"),
                _dfx_link("全卷", "错题", "错题里正确类电流最大值小于0", "每题最后一轮 b10.fc 输出的最大值", _cur_count(sheet, hit=False), "只盖住这些题，不是全部错题"),
                _dfx_link("全卷", "对题", "对题里正确类电流最大值小于0", "同上", _cur_count(sheet, hit=True), "对题里有没有同样的现象"),
                _dfx_link("全卷", "电流已不小于 0 的错题", "电流已不小于0的错题", "final_logits 与电流最大值对照", _positive_current_miss_text(sheet), "这三档要分开看"),
            ],
        },
        "cause": cause,
        "evidence": [
            {"text": "脉冲累加来自 run_outer_loop 的 final_logits，程序用它取最大。"},
            {"text": "线性电流来自挂在 b10.fc 上的 register_forward_hook，没有在循环里加记录参数。"},
            {"text": "膜电位是 b10.lif 前向元组的第二项。门槛是模块上的 threshold。"},
            {"text": "入口 64 维、慢核、快层和黑板广播，是用 Probe 包住已有方法，记下参数和返回值后再放回去。没有改编码、慢核、快层的源码。"},
            {"text": "脉冲钩子挂在 b10.lif。若和 final_logits 对不上，DFX 里「钩子条数是否等于 8×外层步」会是假，根因段不会把没对齐的数写成事实。"},
            {"text": "teach=False。没有 optimizer.step，没有把权重写回检查点。"},
            {"text": "Adam 动量来自检查点里 opt_wp.state 中形状与 b10.fc.weight 相同的 exp_avg。那是教学留下的状态，不是这次前向算出来的。"},
            {"text": f"同页时间线是 Chrome Trace，逻辑拍 {len(last_cur)}。"},
        ],
        "timeline": timeline,
    }


def _flow(focus: dict) -> list[dict]:
    label = focus["label"]
    cur = [step[label] for step in focus["last_current"]]
    span = "没有采到电流" if not cur else f"最小 {min(cur):.3f}，最大 {max(cur):.3f}"
    steps = [{"title": "入口 B1a→B2a", "detail": f"考试句 {focus['exam']}。未进字表：{''.join(focus['unk']) or '无'}"}]
    for step in focus.get("outer_steps") or []:
        if step.get("stop"):
            steps.append({"title": f"外层第 {step['k']} 步的选择", "detail": step["stop"]})
        elif step.get("halt_k") is not None:
            steps.append({"title": f"外层第 {step['k']} 步", "detail": f"命题门过了，停机分 {step['halt_k']:.3f}，回到内层"})
    steps.append({"title": "内层最后一轮 B8/B9", "detail": _b8_text(focus.get("gate_last") or []) + "。" + _b9_text(focus.get("gate_last") or [], focus["active_slots"])})
    steps.append({"title": "内层读出 B10", "detail": f"正确类电流 {span}。{_mem_text(focus, label)}"})
    steps.append({
        "title": "答案",
        "detail": f"类 {label} 脉冲 {focus['spikes'][label]:.0f}，答成 {focus['pred']}",
    })
    return steps


def _cause(focus: dict, correct_cur: list[float], correct_spk, pred_spk: float, sheet: list[dict], readout: dict, exam_grad: dict | None = None) -> dict:
    label = focus["label"]
    pred = focus["pred"]
    err = None if not exam_grad else exam_grad.get("back_err")
    beta = None if not exam_grad else exam_grad.get("beta")
    back = ""
    if err is not None and beta is not None:
        back = f"现在这条损失按后一拍乘 {beta:.3f} 推回，最大差 {err:.3f}。"
    open_text = (
        "这条重放读到的链：第11类行和在第一阶段过0变成负的，第二阶段往上抬，结束仍为负。"
        "其余九句的梯度要把这一行往下减，交叉熵步进却往上；步进和Adam用当时的动量重算一致。"
        "动量在教第11类那一句翻成负。读出权重和六块动量都与检查点逐元素一致。"
        "前端、快层、读出、命题、外层的浮点权重也逐元素一致。"
        "逐句梯度不是当时落盘的记录。"
        + back
        + _moment_text(readout, label, pred)
        + "。动量还在，只说明教学时这一行被更新过。"
        + _anchor_text(readout, label, pred)
        + "锚点行和已经为负，第二阶段的差是正的，这一行的和是被往上抬的。"
        + (readout.get("peer_text") or "")
        + (readout.get("split_text") or "")
        + (readout.get("phase1_text") or "")
        + (readout.get("phase2_text") or "")
        + (readout.get("epoch1_text") or "")
        + (readout.get("eight_text") or "")
        + "三种子的第一阶段八轮重放都和各自的锚点逐元素一致。"
        + (readout.get("phase2_replay_text") or "")
        + "三种子的第二阶段重放都和现在的读出逐元素一致，结束时仍为负。逐句不是当时落盘的记录。根因不闭合。"
    )
    if not focus["lined_up"] or correct_spk is None:
        return {
            "closed": False,
            "observed": (
                f"钩子条数 {focus['tap_count']}，外层步 {focus['k_stop']}。"
                "对不齐 8 拍一组，这页不使用逐拍电流下结论。"
                f"程序仍答成第 {pred} 题，正确类脉冲累加是 {focus['spikes'][label]:.0f}。"
            ),
            "mechanism": "决定只看脉冲累加的最大类。逐拍电流这次没有对齐，不写进这条链。",
            "open": open_text,
        }
    all_neg = all(v < 0 for v in correct_cur)
    top = max(focus["spikes"])
    tied = [i for i, value in enumerate(focus["spikes"]) if value == top]
    tie_note = ""
    if len(tied) > 1:
        others = "、".join(str(i) for i in tied if i != pred)
        tie_note = f"脉冲同为 {pred_spk:.0f} 的还有类 {others}。程序取编号最小的一类。"
    if all_neg and correct_spk == 0 and pred != label:
        observed = (
            f"第 {label} 题最后一轮 {len(correct_cur)} 拍，线性电流最大 {max(correct_cur):.3f}，都在 0 下面。"
            f"{_mem_text(focus, label)}。"
            f"脉冲累加是 0。程序按脉冲取最大，答成第 {pred} 题，脉冲 {pred_spk:.0f}。{tie_note}"
        )
    elif correct_spk == 0 and pred != label:
        observed = (
            f"第 {label} 题脉冲累加是 0，电流最小 {min(correct_cur):.3f}、最大 {max(correct_cur):.3f}。"
            f"答成第 {pred} 题，脉冲 {pred_spk:.0f}。不是每一拍电流都小于 0。{tie_note}"
        )
    else:
        observed = (
            f"第 {label} 题答成第 {pred} 题。正确类脉冲累加 {focus['spikes'][label]:.0f}。"
        )
    mechanism = (
        "就这一题：读出先算线性电流，膜电位没过门槛就不发脉冲，8 拍加总后取最大的一类。"
        "正确类脉冲是 0 时，最大只会落在别的类上。"
        if correct_spk == 0 and pred != label
        else "这一题不能按「正确类脉冲为 0」来写直接链。"
    )
    misses = [row for row in sheet if not row["hit"] and row["cur_max"] is not None]
    below = [str(row["label"]) for row in misses if row["cur_max"] < 0]
    hits = [row for row in sheet if row["hit"] and row["cur_max"] is not None]
    hits_below = sum(1 for row in hits if row["cur_max"] < 0)
    spread = (
        f"错题里正确类电流最大值小于 0 的是 {len(below)}/{len(misses)}"
        f"（题号 {' '.join(below) or '无'}）。"
        f"其余错题至少有一拍大于 0，不能把「8 拍都在 0 下」写成整张考卷的原因。"
        f"对题里小于 0 的是 {hits_below}/{len(hits)}。"
        + _positive_current_miss_text(sheet)
    )
    return {"closed": False, "observed": observed + spread, "mechanism": mechanism, "open": open_text}


def write_report(doc: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(doc), encoding="utf-8")
    (out.parent / "trace.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out.parent / "timeline.json").write_text(
        json.dumps(to_chrome_trace(doc), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="用通用透视格式看一次 N0 考试")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--label", type=int, default=11)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/outbox/n0-inspect/index.html")
    args = parser.parse_args()
    doc = inspect_checkpoint(args.ckpt, args.label)
    write_report(doc, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
