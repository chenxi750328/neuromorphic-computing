#!/usr/bin/env python3
"""完备架构跨进程接着训。

chendong_n0_full_arch_train.py 一次进程里跑完两阶段，不存网。
本文件拆开：进程1教前10、算 Fisher、存盘；进程2载入同一张网，
冻旧行、只教后10、EWC。不回放前10。不是官方门，不翻基底。
两段都跑完，六条齐了才把考试三数公布。公布不是通过。
front 可以是 char 或 hash，只换进网那一层。没带上另一臂的三数时，scores_are_a_pass 保持假。带上了，才按三条线判这一份。一个种子不是三个种子的总通过。
阶段一只有前 10 题，不当通过。
不改 s5_encode.py / s5_substrate.py / s5_slow_fast.py / chendong_pack_jia.py。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.optim as optim
from torch.nn import functional as F

from _paths import DATA, OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import (
    LAMBDA_EWC,
    OLD_ROWS,
    _absorb,
    both_stage_consol_live,
    _acc_full_arch,
    _compare_lines,
    _empty_live,
    _publish_gate,
    _six_checks,
    _stop_surprise,
    _summarize_live,
    _t_info_score_changes,
)
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_consolidate import consolidate_sentence, run_dual_track_consolidation
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop, wh_cap_bce
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_checkpoint import weight_digest
from s5_vocab import build_vocab

DEFAULT_CKPT = DATA / "body/n0-full-arch-persistent.pt"
N_CLS = 20


def _front_fisher_key(front: str) -> str:
    return "hash_fc.weight" if front == "hash" else "syn"


def _fisher_keys(front: str) -> tuple[str, ...]:
    keys = (
        _front_fisher_key(front),
        "b10.fc.weight",
        "b10.fc.bias",
        "b14.Wp.weight",
        "b15.Wh.weight",
        "b15.Wh.bias",
    )
    if front == "hash":
        return keys[:1] + ("hash_fc.bias",) + keys[1:]
    return keys


def _named_ewc(stage1, b10, b14, b15) -> dict[str, torch.Tensor]:
    front = "hash" if getattr(stage1, "front", "char") == "hash" else "char"
    front_w = stage1.hash_fc.weight if front == "hash" else stage1.syn.weight
    named = {
        _front_fisher_key(front): front_w,
        "b10.fc.weight": b10.fc.weight,
        "b10.fc.bias": b10.fc.bias,
        "b14.Wp.weight": b14.Wp.weight,
        "b15.Wh.weight": b15.Wh.weight,
        "b15.Wh.bias": b15.Wh.bias,
    }
    if front == "hash":
        named["hash_fc.bias"] = stage1.hash_fc.bias
    return named


def _bundle_digest(stage1, b6, b10, b14, b15) -> str:
    h = hashlib.sha256()
    for name, mod in (
        ("stage1", stage1),
        ("b6", b6),
        ("b10", b10),
        ("b14", b14),
        ("b15", b15),
    ):
        h.update(name.encode())
        h.update(weight_digest(mod).encode())
    return h.hexdigest()[:16]


def _old_rows_digest(b10: B10Readout) -> str:
    w = b10.fc.weight.detach()[:10].cpu().contiguous().numpy().tobytes()
    b = b10.fc.bias.detach()[:10].cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(w + b).hexdigest()[:16]


def _build(seed: int, front: str = "char"):
    if front not in ("char", "hash"):
        raise ValueError(front)
    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(seed)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9, front=front)
    torch.manual_seed(seed)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    front_params = stage1.hash_fc.parameters() if front == "hash" else stage1.syn.parameters()
    opt_wp = optim.Adam(
        list(front_params)
        + list(b10.parameters())
        + list(b14.Wp.parameters())
        + list(b15.Wh.parameters()),
        lr=3e-3,
        weight_decay=0.0,
    )
    opt_wh = opt_wp
    return rows, stage1, b6, b10, b14, b15, opt_wp, opt_wh


def _save(path: Path, blob: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, path)


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _gate_three(
    six_ok: bool,
    exam_first: float,
    exam_second: float,
    retest_first: float,
    hash_scores: dict | None = None,
) -> dict:
    """六条没齐，考试三数不出。齐了只是公布。

    通过还要比同一个种子的哈希对照：前 10 条不低于，后两条严格更高。
    没带对照，就不能写成通过。一个种子也不是三个种子的总通过。
    """
    raw = {
        "exam_first": exam_first,
        "exam_second": exam_second,
        "retest_first": retest_first,
    }
    gate = _publish_gate(six_ok, raw)
    passed = False
    if six_ok and hash_scores is not None:
        lines = _compare_lines(
            exam_first,
            float(hash_scores["exam_first"]),
            exam_second,
            float(hash_scores["exam_second"]),
            retest_first,
            float(hash_scores["retest_first"]),
        )
        passed = bool(lines["line1_pass"] and lines["line2_pass"] and lines["line3_pass"])
    return {
        "exam_first": gate["exam_first"],
        "exam_second": gate["exam_second"],
        "retest_first": gate["retest_first"],
        "scores_are_a_pass": passed,
        "scores_withheld_reason": gate["reason"],
        "raw_scores": raw,
    }


def run_full_arch_phase(
    ckpt_path: Path,
    epochs: int = 1,
    seed: int = 0,
    front: str = "char",
    hash_scores: dict | None = None,
) -> dict:
    rows = _facts()
    first, second = rows[:10], rows[10:]
    device = torch.device("cpu")
    ckpt_path = Path(ckpt_path)
    phase_done = 0
    if ckpt_path.is_file():
        phase_done = int(_load(ckpt_path).get("phase_done") or 0)

    if phase_done >= 2:
        blob = _load(ckpt_path)
        rows_all, stage1, b6, b10, b14, b15, _opt_wp, _opt_wh = _build(
            int(blob.get("seed") or seed),
            str(blob.get("front") or "char"),
        )
        stage1.load_state_dict(blob["stage1"])
        b6.load_state_dict(blob["b6"])
        b10.load_state_dict(blob["b10"])
        b14.load_state_dict(blob["b14"])
        b15.load_state_dict(blob["b15"])
        digest = _bundle_digest(stage1, b6, b10, b14, b15)
        step = int(blob["step"])
        # 换问法前 10 是阶段一结束时的分数。此刻的网已经教过后 10，再考前 10 是回考。
        stored_first = blob.get("exam_first")
        if isinstance(stored_first, (int, float)) and not isinstance(stored_first, bool):
            exam_first = float(stored_first)
        else:
            exam_first = None
        # 旧存盘没有快层突触。载入时留下的是这次构造的初值，不是文件里学过的那份。
        # 在这份网上重考后 10 和回考，不是这份存盘的考试。
        fast_saved = isinstance(blob.get("b6"), dict) and "Wf" in blob["b6"]
        if fast_saved:
            exam_second = _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam")
            retest_first = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")
        else:
            exam_second = None
            retest_first = None
        six = blob.get("six_checks")
        if not fast_saved:
            gated = {
                "exam_first": None,
                "exam_second": None,
                "retest_first": None,
                "scores_are_a_pass": False,
                "raw_scores": {
                    "exam_first": exam_first,
                    "exam_second": None,
                    "retest_first": None,
                },
                "scores_withheld_reason": "存盘没有快层突触，后 10 和回考不能在这份网上重算",
            }
        elif isinstance(six, dict) and exam_first is not None:
            gated = _gate_three(
                bool(six.get("all_six")),
                exam_first,
                exam_second,
                retest_first,
                hash_scores,
            )
        elif isinstance(six, dict):
            gated = {
                "exam_first": None,
                "exam_second": None,
                "retest_first": None,
                "scores_are_a_pass": False,
                "raw_scores": {
                    "exam_first": None,
                    "exam_second": exam_second,
                    "retest_first": retest_first,
                },
                "scores_withheld_reason": "存盘没有阶段一的换问法分数，三数不当通过",
            }
        else:
            gated = {
                "exam_first": None,
                "exam_second": None,
                "retest_first": None,
                "scores_are_a_pass": False,
                "raw_scores": {
                    "exam_first": exam_first,
                    "exam_second": exam_second,
                    "retest_first": retest_first,
                },
                "scores_withheld_reason": "存盘没有六条自检，三数不当通过",
            }
        return {
            "is_first_ever_process": False,
            "already_done": True,
            "phase": 2,
            "step_before": step,
            "step_after": step,
            "weight_digest_before": digest,
            "weight_digest_after": digest,
            "weight_changed_this_process": False,
            **gated,
            "six_checks": six,
            "diag_exam_first": blob.get("diag_exam_first"),
            "diag_exam_second": blob.get("diag_exam_second"),
            "diag_retest_first": blob.get("diag_retest_first"),
            "replayed_first_ten": False,
            "n_facts": len(rows_all),
            "ckpt": str(ckpt_path),
        }

    if phase_done < 1:
        rows_all, stage1, b6, b10, b14, b15, opt_wp, opt_wh = _build(seed, front)
        digest_before = _bundle_digest(stage1, b6, b10, b14, b15)
        wf0 = b6.Wf.detach().clone()
        wp0 = b14.Wp.weight.detach().clone()
        wg0 = b15.Wg.weight.detach().clone()
        wh0 = b15.Wh.weight.detach().clone()
        live = _empty_live()
        write_log: list[dict] = []
        m_epoch_means: list[float] = []
        surprise_epoch_means: list[float] = []
        for _epoch in range(epochs):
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
                    y=int(rec["label"]), teach=True, k_loop=6,
                    train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
                    write_log=write_log, wh_cap_supervise=True,
                )
                consolidate_sentence(b6, b10, bb, write_log[n_log:])
                _absorb(live, out)
                epoch_abs += float(out["m_abs_sum"])
                epoch_n += int(out["m_n"])
                epoch_surp += _stop_surprise(out["final_logits"], int(rec["label"]))
                epoch_sent += 1
            m_epoch_means.append(epoch_abs / epoch_n if epoch_n else 0.0)
            surprise_epoch_means.append(epoch_surp / epoch_sent if epoch_sent else 0.0)
        consol = run_dual_track_consolidation(b10, write_log)
        b10.load_state_dict(consol["gate_state"])
        gate_w = b10.fc.weight.detach().clone()
        b10.load_state_dict(consol["diag_state"])
        consol_differ = not torch.equal(b10.fc.weight.detach(), gate_w)
        # 诊断轨留下改后的读出。分数另记，不拿来当换问法。
        diag_exam_first = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")
        b10.load_state_dict(consol["gate_state"])
        exam_after_consol = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")
        named = _named_ewc(stage1, b10, b14, b15)
        fisher = {n: torch.zeros_like(p) for n, p in named.items()}
        for rec in first:
            for p in named.values():
                p.grad = None
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=False, k_loop=6,
            )
            loss = F.cross_entropy(out["final_logits"], torch.tensor([int(rec["label"])]))
            bce = wh_cap_bce(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9))
            if bce is not None:
                loss = loss + bce
            loss.backward()
            for n, p in named.items():
                if p.grad is not None:
                    fisher[n] = fisher[n] + p.grad.detach() ** 2
        for n in fisher:
            fisher[n] = fisher[n] / max(len(first), 1)
        theta_star = {n: p.detach().clone() for n, p in named.items()}
        opt_wp.zero_grad(set_to_none=True)
        exam_first = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")
        assert abs(exam_first - exam_after_consol) < 1e-9, "Fisher 前向不改权，换问法应与回灌后一致"
        digest_after = _bundle_digest(stage1, b6, b10, b14, b15)
        step_after = epochs * len(first)
        _save(
            ckpt_path,
            {
                "phase_done": 1,
                "step": step_after,
                "seed": seed,
                "front": front,
                "stage1": stage1.state_dict(),
                "b6": b6.state_dict(),
                "b10": b10.state_dict(),
                "b14": b14.state_dict(),
                "b15": b15.state_dict(),
                "opt_wp": opt_wp.state_dict(),
                "opt_wh": opt_wh.state_dict(),
                "fisher": {k: v.detach().cpu() for k, v in fisher.items()},
                "theta_star": {k: v.detach().cpu() for k, v in theta_star.items()},
                "lambda_ewc": LAMBDA_EWC,
                "m_epoch_means_phase1": m_epoch_means,
                "surprise_epoch_means_phase1": surprise_epoch_means,
                "exam_first": exam_first,
                "diag_exam_first": diag_exam_first,
                "live": live,
                "wf0": wf0,
                "wp0": wp0,
                "wg0": wg0,
                "wh0": wh0,
                "consol_differ": consol_differ,
            },
        )
        return {
            "is_first_ever_process": True,
            "already_done": False,
            "phase": 1,
            "step_before": 0,
            "step_after": step_after,
            "weight_digest_before": digest_before,
            "weight_digest_after": digest_after,
            "weight_changed_this_process": digest_before != digest_after,
            "exam_first": exam_first,
            "scores_are_a_pass": False,
            "trained_label_lo": 0,
            "trained_label_hi": 9,
            "replayed_first_ten": False,
            "n_facts": len(rows_all),
            "ckpt": str(ckpt_path),
            "lambda_ewc": LAMBDA_EWC,
            "m_epoch_means_phase1": m_epoch_means,
            "surprise_epoch_means_phase1": surprise_epoch_means,
            "diag_exam_first": diag_exam_first,
        }

    blob = _load(ckpt_path)
    saved_front = str(blob.get("front") or "char")
    if saved_front not in ("char", "hash"):
        saved_front = "char"
    # 正文：检查点里要有 Wf 和资格迹，下一进程才接着用。
    # 缺了就按零载入再教后 10，不是这份存盘的后半段。
    b6_blob = blob.get("b6") if isinstance(blob.get("b6"), dict) else {}
    b15_blob = blob.get("b15") if isinstance(blob.get("b15"), dict) else {}
    missing_traces = [
        name
        for name, bag in (("Wf", b6_blob), ("e", b6_blob), ("e_g", b15_blob))
        if name not in bag
    ]
    fisher_blob = blob.get("fisher") if isinstance(blob.get("fisher"), dict) else {}
    # 与 _named_ewc 同一套名字。字表臂的键仍是 syn。哈希臂换成 hash_fc.weight。
    fisher_keys = _fisher_keys(saved_front)
    missing_fisher = [name for name in fisher_keys if name not in fisher_blob]
    theta_blob = blob.get("theta_star") if isinstance(blob.get("theta_star"), dict) else {}
    missing_theta = [name for name in fisher_keys if name not in theta_blob]
    if missing_traces or missing_fisher or missing_theta:
        step_kept = int(blob.get("step") or 0)
        if missing_traces:
            reason = "存盘没有快层或资格迹，后半段不接着训"
        elif missing_fisher:
            reason = "存盘的 Fisher 没盖住反传参数，后半段不接着训"
        else:
            reason = "存盘的 θ* 没盖住反传参数，后半段不接着训"
        return {
            "is_first_ever_process": False,
            "already_done": False,
            "phase": 1,
            "step_before": step_kept,
            "step_after": step_kept,
            "weight_changed_this_process": False,
            "scores_are_a_pass": False,
            "exam_first": None,
            "exam_second": None,
            "retest_first": None,
            "scores_withheld_reason": reason,
            "missing_traces": missing_traces,
            "missing_fisher": missing_fisher,
            "missing_theta": missing_theta,
            "replayed_first_ten": False,
            "ckpt": str(ckpt_path),
        }
    needed_phase1 = (
        "stage1",
        "b10",
        "b14",
        "opt_wp",
        "opt_wh",
        "live",
        "wf0",
        "wp0",
        "wg0",
        "wh0",
        "consol_differ",
        "exam_first",
    )
    missing_phase1 = [name for name in needed_phase1 if name not in blob]
    if missing_phase1:
        step_kept = int(blob.get("step") or 0)
        return {
            "is_first_ever_process": False,
            "already_done": False,
            "phase": 1,
            "step_before": step_kept,
            "step_after": step_kept,
            "weight_changed_this_process": False,
            "scores_are_a_pass": False,
            "exam_first": None,
            "exam_second": None,
            "retest_first": None,
            "scores_withheld_reason": "存盘缺阶段一记录，后半段不接着训",
            "missing_phase1": missing_phase1,
            "replayed_first_ten": False,
            "ckpt": str(ckpt_path),
        }
    _rows, stage1, b6, b10, b14, b15, opt_wp, opt_wh = _build(
        int(blob.get("seed") or seed),
        saved_front,
    )
    stage1.load_state_dict(blob["stage1"])
    b6.load_state_dict(blob["b6"])
    b10.load_state_dict(blob["b10"])
    b14.load_state_dict(blob["b14"])
    b15.load_state_dict(blob["b15"])
    opt_wp.load_state_dict(blob["opt_wp"])
    opt_wh.load_state_dict(blob["opt_wh"])
    b10.zero_frozen_adam_moments(opt_wp)
    digest_before = _bundle_digest(stage1, b6, b10, b14, b15)
    old_before = _old_rows_digest(b10)
    step_before = int(blob["step"])
    named = _named_ewc(stage1, b10, b14, b15)
    fisher = {k: v.clone() for k, v in blob["fisher"].items()}
    theta_star = {k: v.clone() for k, v in blob["theta_star"].items()}
    b10.freeze_fc_rows(OLD_ROWS)
    live = blob["live"]
    wf0 = blob["wf0"]
    wp0 = blob["wp0"]
    wg0 = blob["wg0"]
    wh0 = blob["wh0"]
    write_log_stage2: list[dict] = []
    surprise_phase2: list[float] = []
    for _epoch in range(epochs):
        epoch_surp = 0.0
        epoch_sent = 0
        for rec in second:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            n_log = len(write_log_stage2)
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=6,
                train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
                write_log=write_log_stage2, wh_cap_supervise=True,
                ewc={
                    "fisher": fisher,
                    "theta_star": theta_star,
                    "lambda": LAMBDA_EWC,
                    "named_params": named,
                },
            )
            consolidate_sentence(b6, b10, bb, write_log_stage2[n_log:])
            _absorb(live, out)
            epoch_surp += _stop_surprise(out["final_logits"], int(rec["label"]))
            epoch_sent += 1
        surprise_phase2.append(epoch_surp / epoch_sent if epoch_sent else 0.0)
    old_after = _old_rows_digest(b10)
    digest_after = _bundle_digest(stage1, b6, b10, b14, b15)
    step_after = step_before + epochs * len(second)
    consol2 = run_dual_track_consolidation(b10, write_log_stage2)
    b10.load_state_dict(consol2["gate_state"])
    exam_second = _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam")
    retest_first = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")
    b10.load_state_dict(consol2["diag_state"])
    exam_second_diag = _acc_full_arch(stage1, b6, b10, b14, b15, second, "exam")
    retest_first_diag = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")
    b10.load_state_dict(consol2["gate_state"])
    arch_live = _summarize_live(
        live,
        float((b14.Wp.weight.detach() - wp0).norm()),
        float((b15.Wg.weight.detach() - wg0).norm()),
        float((b15.Wh.weight.detach() - wh0).norm()),
    )
    t_info = _t_info_score_changes(stage1, b6, b10, first[0]["teach"], device)
    surprise_means = list(blob.get("surprise_epoch_means_phase1") or [])
    six = _six_checks(
        t_info=t_info,
        delta_wf=float((b6.Wf.detach() - wf0).norm()),
        m_means=list(blob.get("m_epoch_means_phase1") or []),
        surprise_means=surprise_means,
        surprise_means_phase2=surprise_phase2,
        blocked=int(live["blocked"]),
        candidates=int(live["candidates"]),
        samples=int(live["samples"]),
        samples_with_repl=int(live["samples_with_repl"]),
        max_active=int(live["max_active"]),
        slots_used=int(live["slots_used"]),
        consol_differ=both_stage_consol_live(bool(blob["consol_differ"]), consol2["consol_live_pass"]),
        loop_a=arch_live["loop_live_a"],
        loop_b=arch_live["loop_live_b"],
        loop_c=arch_live["loop_live_c"],
        loop_d=arch_live["loop_live_d"],
    )
    gated = _gate_three(
        bool(six["all_six"]),
        float(blob["exam_first"]),
        exam_second,
        retest_first,
        hash_scores,
    )
    _save(
        ckpt_path,
        {
            "phase_done": 2,
            "step": step_after,
            "seed": int(blob.get("seed") or seed),
            "front": saved_front,
            "stage1": stage1.state_dict(),
            "b6": b6.state_dict(),
            "b10": b10.state_dict(),
            "b14": b14.state_dict(),
            "b15": b15.state_dict(),
            "opt_wp": opt_wp.state_dict(),
            "opt_wh": opt_wh.state_dict(),
            "fisher": {k: v.detach().cpu() for k, v in fisher.items()},
            "theta_star": {k: v.detach().cpu() for k, v in theta_star.items()},
            "lambda_ewc": LAMBDA_EWC,
            "m_epoch_means_phase1": blob.get("m_epoch_means_phase1"),
            "surprise_epoch_means_phase1": surprise_means,
            "surprise_epoch_means_phase2": surprise_phase2,
            "six_checks": six,
            "exam_first": float(blob["exam_first"]),
            "diag_exam_first": blob.get("diag_exam_first"),
            "diag_exam_second": exam_second_diag,
            "diag_retest_first": retest_first_diag,
        },
    )
    return {
        "is_first_ever_process": False,
        "already_done": False,
        "phase": 2,
        "step_before": step_before,
        "step_after": step_after,
        "weight_digest_before": digest_before,
        "weight_digest_after": digest_after,
        "weight_changed_this_process": digest_before != digest_after,
        **gated,
        "six_checks": six,
        "diag_exam_first": blob.get("diag_exam_first"),
        "diag_exam_second": exam_second_diag,
        "diag_retest_first": retest_first_diag,
        "phase2_consol_live_pass": consol2["consol_live_pass"],
        "fc_old_rows_digest_before": old_before,
        "fc_old_rows_digest_after": old_after,
        "trained_label_lo": 10,
        "trained_label_hi": 19,
        "replayed_first_ten": False,
        "n_facts": len(rows),
        "ckpt": str(ckpt_path),
        "lambda_ewc": LAMBDA_EWC,
        "m_epoch_means_phase1": blob.get("m_epoch_means_phase1"),
        "surprise_epoch_means_phase1": blob.get("surprise_epoch_means_phase1"),
        "surprise_epoch_means_phase2": surprise_phase2,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="完备架构跨进程接着训")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()
    ckpt = Path(args.ckpt)
    if args.reset and ckpt.is_file():
        ckpt.unlink()
    result = run_full_arch_phase(ckpt, args.epochs)
    payload = {
        "schema": "chendong-n0-full-arch-persistent-v0",
        "ok": True,
        "has_neural_substrate": False,
        "object": "N0-full-arch",
        "note": "完备架构跨进程接着训。推进面，不是官方五种子门，不翻基底。",
        **result,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    (OUTBOX / "n0-full-arch-persistent-latest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
