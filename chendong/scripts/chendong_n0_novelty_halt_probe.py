#!/usr/bin/env python3
"""只读检查点：新奇门挡住的候选里，有多少次让外层提前停。不改 τ，不写检查点。"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import s5_arch_outer_loop as ol
from _paths import OUTBOX
from chendong_n0_full_arch_persistent import _build, _load
from s5_arch_blackboard import Blackboard
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif

_ORIG = ol.run_one_sample_tick_loop
_STEPS: list[dict] = []


def _wrap(*args, **kwargs):
    stats = _ORIG(*args, **kwargs)
    _STEPS.append(stats)
    return stats


def _no_slot_all_blocked(stop, candidates: int, blocked: int, new_n: int) -> bool:
    """新奇门让外层停，只有「没有仍亮的新槽，且候选全被挡住」。"""
    return stop == "H2_no_live_new_slot" and candidates > 0 and blocked == candidates and new_n == 0


def _one(stage1, b6, b10, b14, b15, device, text: str, label: int) -> dict:
    _STEPS.clear()
    bb = Blackboard()
    v = stage1._b1a_b2a_b3(text, device)
    with torch.no_grad():
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=None, teach=False, k_loop=6,
        )
    last = _STEPS[-1] if _STEPS else {}
    blocked = int(last.get("blocked_count", 0))
    candidates = int(last.get("total_candidates", 0))
    new_n = len(last.get("new_or_replaced_slots") or [])
    last_step = out["per_step"][-1] if out["per_step"] else {}
    stop = last_step.get("stop") or out["stop_reason"]
    no_slot = stop == "H2_no_live_new_slot"
    blocked_all = _no_slot_all_blocked(stop, candidates, blocked, new_n)
    return {
        "label": label,
        "k_stop": int(out["k_stop"]),
        "stop": stop,
        "tick_blocked": int(out["tick_blocked"]),
        "tick_candidates": int(out["tick_candidates"]),
        "last_blocked": blocked,
        "last_candidates": candidates,
        "last_new": new_n,
        "halt_by_no_slot": no_slot,
        "no_slot_and_all_blocked": blocked_all,
    }


def main() -> None:
    ol.run_one_sample_tick_loop = _wrap
    body = Path(__file__).resolve().parents[1] / "data/body"
    device = torch.device("cpu")
    seeds = []
    for seed in (0, 1, 2):
        path = body / f"n0-full-arch-rerun-20260929-seed{seed}-char.pt"
        blob = _load(path)
        rows, stage1, b6, b10, b14, b15, _opt_wp, _opt_wh = _build(seed, "char")
        stage1.load_state_dict(blob["stage1"])
        b6.load_state_dict(blob["b6"])
        b10.load_state_dict(blob["b10"])
        b14.load_state_dict(blob["b14"])
        b15.load_state_dict(blob["b15"])
        items = [_one(stage1, b6, b10, b14, b15, device, rec["exam"], int(rec["label"])) for rec in rows]
        blocked = sum(it["tick_blocked"] for it in items)
        candidates = sum(it["tick_candidates"] for it in items)
        seeds.append({
            "seed": seed,
            "n": len(items),
            "blocked": blocked,
            "candidates": candidates,
            "block_rate": blocked / candidates if candidates else 0.0,
            "h2_no_slot": sum(it["halt_by_no_slot"] for it in items),
            "no_slot_and_all_blocked": sum(it["no_slot_and_all_blocked"] for it in items),
            "h2_prop": sum(it["stop"] == "H2_prop_gate_fail" for it in items),
            "stop_at_step1": sum(it["k_stop"] == 1 for it in items),
            "items": items,
        })
    out = {
        "schema": "n0-novelty-halt-v0",
        "written_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "note": "只读字臂检查点，考试句 teach=False。不改 τ，不写检查点。新奇门能让外层停，只有「没有仍亮的新槽」。",
        "seeds": [{k: v for k, v in row.items() if k != "items"} | {"step1_labels": [it["label"] for it in row["items"] if it["k_stop"] == 1]} for row in seeds],
        "checkpoint_written": False,
    }
    path = OUTBOX / "n0-novelty-halt-20260930.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)
    for row in seeds:
        print(
            f"seed{row['seed']} block {row['blocked']}/{row['candidates']} "
            f"rate {row['block_rate']:.3f} no_slot {row['h2_no_slot']} "
            f"all_blocked_halt {row['no_slot_and_all_blocked']} "
            f"prop {row['h2_prop']} step1 {row['stop_at_step1']}"
        )


if __name__ == "__main__":
    main()
