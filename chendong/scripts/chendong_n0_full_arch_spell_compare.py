#!/usr/bin/env python3
"""完整架构「门形」当前尺 ①②③：char(完备架构) vs hash(并排哈希)，带已批准 spell 旋钮。

背景：`docs/phase4_poc_evidence/完备架构训练口径核查_20261006.md` §5 建议 2——
设计稿 §C-1 记的「当前尺 ①②③=0.0」是**默认无旋钮**跑法；要一个当前尺的门形数，
需按已批准的 `n0-answer-spell` 那组旋钮（`-w`、`-ctr0.5-ctrspk-ctr2`、80 epoch）两臂同跑。

本脚本**不覆盖**官方件，另写 `n0-full-arch-spell-compare-*.json`；纯推进面，不当过门声明。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import _compare_lines, _publish_gate, _run_protocol
from s5_vocab import build_vocab

EPOCHS = 80
SPELL_KW = dict(
    epochs=EPOCHS,
    class_weighted=True,
    contrast_w=0.5,
    contrast_level="spike",
    contrast_stage2=True,
)


def main() -> int:
    seeds = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0]
    tag = sys.argv[2] if len(sys.argv) > 2 else "seed0"
    rows = _facts()
    first, second = rows[:10], rows[10:]
    vocab = build_vocab([r["teach"] for r in rows])
    results = []
    for seed in seeds:
        char = _run_protocol(seed, vocab, first, second, "char", **SPELL_KW)
        paired = _run_protocol(seed, vocab, first, second, "hash", **SPELL_KW)
        lines = _compare_lines(
            char["exam_first"],
            paired["exam_first"],
            char["exam_second"],
            paired["exam_second"],
            char["retest_first"],
            paired["retest_first"],
        )
        six_ok = bool(char["arch_live"]["six_checks"]["all_six"])
        raw = {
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
        gate = _publish_gate(six_ok, raw)
        results.append({
            "seed": seed,
            "gate": gate,
            "raw_scores_always": raw,  # 无论六自检是否齐都留原始分（门不发布时也不丢证据）
            "six_checks_short": {k: char["arch_live"]["six_checks"][k]
                                 for k in ("T-INFO", "FAST-LIVE", "NG-LIVE", "WS-LIVE",
                                           "CONSOL-LIVE", "LOOP-LIVE", "all_six", "m_means_strictly_down")},
            "stop_reason_counts": {r: char["stop_reasons"].count(r) for r in set(char["stop_reasons"])},
            "k_stop_distribution": sorted(set(char["k_stops"])),
        })
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)

    payload = {
        "schema": "chendong-n0-full-arch-spell-compare-v0",
        "ok": True,
        "has_neural_substrate": False,
        "decides_complete_architecture": False,
        "official_gate": False,
        "note": (
            "推进面：完整架构(char) vs 并排哈希(hash)，带已批准 n0-answer-spell 旋钮"
            "(-w -ctr0.5-ctrspk-ctr2, 80 epoch)。当前尺=答案串精确匹配。"
            "不覆盖官方件；不当过门声明。"
        ),
        "knobs": {"epochs": EPOCHS, "class_weighted": True, "contrast_w": 0.5,
                  "contrast_level": "spike", "contrast_stage2": True},
        "seeds": seeds,
        "results": results,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    dest = OUTBOX / f"n0-full-arch-spell-compare-{tag}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", dest, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
