#!/usr/bin/env python3
"""B6+B7+B8+B9+B10 闭环接上真实20条考卷：WS-LIVE/NG-LIVE 跑真数据，不是合成向量。

每条句子（teach/exam）独立开一块新黑板——文档只明写「跨外层步不清空」（同一句话
内 B14/B15 多步迭代），没有说跨不同句子要不要清空；按最保守读法，句子之间各自
一块新黑板，不跨句子共享工作记忆状态（B14/B15 未接，本探针不涉及外层步）。

不改 s5_encode.py / s5_substrate.py / s5_slow_fast.py / chendong_pack_jia.py。
不训练慢核（B2a/B10 权重不改），只跑前向、收 WS-LIVE/NG-LIVE 统计。
不翻 hasNeuralSubstrate。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import torch

from _paths import OUTBOX
from chendong_exam_facts import _facts
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard, run_one_sample_tick_loop
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_vocab import build_vocab


def _run_corpus(seed: int) -> dict:
    torch.manual_seed(seed)
    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)

    total_blocked = 0
    total_candidates = 0
    total_replacements = 0
    max_active_seen = 0
    per_sentence = []

    for rec in rows:
        b6 = B6FastLayer()
        b10 = B10Readout()
        bb = Blackboard()
        lif5 = make_b5_lif(beta=0.9)
        v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))  # 复用 B1a/B2a/B3
        stats = run_one_sample_tick_loop(v, b6, b10, bb, lif5, y=int(rec["label"]), t_steps=8, teach=True)
        total_blocked += stats["gate_block_rate"] * 24  # 8拍*3源
        total_candidates += 24
        total_replacements += stats["replacements"]
        max_active_seen = max(max_active_seen, stats["max_active"])
        per_sentence.append(
            {
                "id": rec["id"],
                "gate_block_rate": stats["gate_block_rate"],
                "replacements": stats["replacements"],
                "max_active": stats["max_active"],
                "slots_used": stats["slots_used"],
            }
        )

    gate_block_rate = total_blocked / max(total_candidates, 1)
    replacements_share = sum(1 for s in per_sentence if s["replacements"] > 0) / len(per_sentence)

    return {
        "seed": seed,
        "n_sentences": len(rows),
        "vocab_size": vocab.size,
        "gate_block_rate": gate_block_rate,
        "ng_live_pass": 0.0 < gate_block_rate < 1.0,
        "max_active_overall": max_active_seen,
        "ws_live_max_active_pass": max_active_seen <= 8,
        "replacements_total": total_replacements,
        "sentences_with_replacements_share": replacements_share,
        "ws_live_replacements_pass": total_replacements > 0,
        "per_sentence": per_sentence,
    }


def main() -> int:
    seeds = [0, 1, 2]
    results = [_run_corpus(s) for s in seeds]
    all_ws_live = all(r["ws_live_max_active_pass"] and r["ws_live_replacements_pass"] for r in results)
    all_ng_live = all(r["ng_live_pass"] for r in results)

    payload = {
        "schema": "chendong-arch-blackboard-probe-v0",
        "ok": True,
        "has_neural_substrate": False,
        "decides_complete_architecture": False,
        "spec": "docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §6.1/6.2/7.6",
        "note_on_blackboard_scope": (
            "文档只明写「跨外层步不清空」（B14/B15未接）。跨不同句子是否清空未明写，"
            "本探针按最保守读法每句独立开新黑板，不跨句子共享，不编新架构假设。"
        ),
        "arch_live_checks": {
            "WS_LIVE": all_ws_live,
            "NG_LIVE": all_ng_live,
        },
        "seeds": seeds,
        "results": results,
        "note": "只跑前向收自检统计，不训练B2a/B10权重，慢核反传训练接入未做。",
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "arch-blackboard-probe-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "results"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
