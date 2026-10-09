#!/usr/bin/env python3
"""按写字损失从初值另起训一个种子。新检查点，不覆盖 09-29 那份。

分数是推进面：换问法能不能把答案写出来。不是官方门的小读出 0.37625。
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone

import torch

from _paths import DATA, OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import _acc_full_arch, _fresh_same_arch, _run_protocol
from s5_answer import AnswerReadout
from s5_vocab import build_vocab

OLD = DATA / "body" / "n0-full-arch-rerun-20260929-seed0-char.pt"


def parse_spell_suffix(suffix: str) -> dict:
    """把检查点后缀译成写字旋钮。与 main 原来的内联解析同一套规则。"""
    m_ctr = re.search(r"-ctr(\d+\.\d+)", suffix)
    if m_ctr:
        contrast_w = float(m_ctr.group(1))
    else:
        contrast_w = float(os.environ.get("NEURO_CONTRAST_W", "1.0")) if "-ctr" in suffix else 0.0
    m_mrg = re.search(r"-mrg([0-9.]+)", suffix)
    m_idfp = re.search(r"-idfp([0-9.]+)", suffix)
    m_slotk = re.search(r"-slotk(\d+)", suffix)
    m_ctrtau = re.search(r"-ctrtau([0-9.]+)", suffix)
    return {
        "class_weighted": "-w" in suffix,
        "extra_dim": 64 if "-aux" in suffix else 0,
        "aux_detach": "-auxd" in suffix,
        "contrast_w": contrast_w,
        "contrast_margin": float(m_mrg.group(1)) if m_mrg else 0.0,
        "contrast_tau": float(m_ctrtau.group(1)) if m_ctrtau else 0.07,
        "contrast_level": "spike" if "-ctrspk" in suffix else "current",
        "contrast_stage2": "-ctr2" in suffix,
        "idf_pow": float(m_idfp.group(1)) if m_idfp else 1.0,
        "front": "hash" if "-hash" in suffix else ("charmix" if "-charmix" in suffix else "char"),
        "slot_extra": "-slot" in suffix,
        "slot_k": int(m_slotk.group(1)) if m_slotk else 1,
    }


def main() -> None:
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    suffix = sys.argv[2] if len(sys.argv) > 2 else ""
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    knobs = parse_spell_suffix(suffix)
    contrast_w = knobs["contrast_w"]
    contrast_margin = knobs["contrast_margin"]
    idf_pow = knobs["idf_pow"]
    front = knobs["front"]
    slot_extra = knobs["slot_extra"]
    slot_k = knobs["slot_k"]
    contrast_tau = knobs["contrast_tau"]
    contrast_level = knobs["contrast_level"]
    contrast_stage2 = knobs["contrast_stage2"]
    tag = f"n0-answer-spell-20261002-seed{seed}-e{epochs}{suffix}"
    new = DATA / "body" / f"{tag}.pt"
    report = OUTBOX / f"{tag}.json"
    before = OLD.stat().st_mtime_ns
    rows = _facts()
    first, second = rows[:10], rows[10:]
    vocab = build_vocab([r["teach"] for r in rows])
    trained = _run_protocol(
        seed, vocab, first, second, front, keep_state=True, epochs=epochs,
        class_weighted=knobs["class_weighted"], extra_dim=knobs["extra_dim"],
        aux_detach=knobs["aux_detach"],
        contrast_w=contrast_w,
        contrast_margin=contrast_margin,
        contrast_tau=contrast_tau,
        contrast_level=contrast_level,
        contrast_stage2=contrast_stage2,
        idf_pow=idf_pow,
        slot_extra=slot_extra,
        slot_k=slot_k,
    )
    state = trained.pop("state")
    new.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, new)

    stage1, b6, b10, b14, b15, _opt, _opt_wh, _device = _fresh_same_arch(
        seed, vocab, state.get("front", "char")
    )
    stage1.load_state_dict(state["stage1"])
    stage1.idf_pow = float(state.get("idf_pow", 1.0))
    b6.load_state_dict(state["b6"])
    b10.load_state_dict(state["b10"])
    b14.load_state_dict(state["b14"])
    b15.load_state_dict(state["b15"])
    head = AnswerReadout(state["symbols"], extra_dim=int(state.get("extra_dim", 0)))
    head.load_state_dict(state["answer_head"])
    _slot = bool(state.get("slot_extra", False))
    _uf = bool(state.get("use_front", True))
    _sk = int(state.get("slot_k", 1))
    exam_all = _acc_full_arch(stage1, b6, b10, b14, b15, rows, "exam", head, slot_extra=_slot, use_front=_uf, slot_k=_sk)
    teach_all = _acc_full_arch(stage1, b6, b10, b14, b15, rows, "teach", head, slot_extra=_slot, use_front=_uf, slot_k=_sk)
    after = OLD.stat().st_mtime_ns
    if before != after:
        raise SystemExit("old checkpoint mtime changed")
    payload = {
        "schema": "n0-answer-spell-train-v0",
        "has_neural_substrate": False,
        "official_gate": False,
        "note": "推进面。从初值按写字损失训一个种子。不是官方门小读出。",
        "epochs": epochs,
        "seed": seed,
        "checkpoint": new.name,
        "class_weighted": "-w" in suffix,
        "front": front,
        "slot_extra": slot_extra,
        "slot_k": slot_k,
        "contrast_w": contrast_w,
        "contrast_margin": contrast_margin,
        "contrast_tau": contrast_tau,
        "contrast_level": contrast_level,
        "contrast_stage2": contrast_stage2,
        "idf_pow": idf_pow,
        "old_checkpoint_mtime_unchanged": True,
        "exam_spell": exam_all,
        "teach_spell": teach_all,
        "exam_first": trained["exam_first"],
        "exam_second": trained["exam_second"],
        "retest_first": trained["retest_first"],
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
