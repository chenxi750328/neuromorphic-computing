#!/usr/bin/env python3
"""补选项 d 的严谨论证（不是实现，是反事实数字）：C1/C2 用累计脉冲计数打分、
C3 用瞬时向量打分，量纲不对等——但这条不公平在实际竞争里到底改不改结果？

方法（跟 Fable 论证选项 a 时用的"反事实"手法一致）：真跑一遍完整 8 拍循环，
逐拍记录 C1/C2/C3 的原始向量，事后用两种打分口径重算"谁该赢"，对比两种口径
下赢家是否一致。若绝大多数拍两种口径选出同一个赢家，说明这条不公平在当前
数据规模下**不实质影响结果**，(d) 可以先搭着不动；若经常改变赢家，才是
(d) 真正值得优先做的证据。

不改任何主干代码，只读，不产生训练结果，不进 gate/diagnostic 判据。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import torch

from _paths import OUTBOX
from chendong_exam_facts import _facts
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard, _score
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import latency_encode, make_b5_lif
from s5_vocab import build_vocab

SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))


def probe_one_seed(seed: int) -> dict:
    torch.manual_seed(seed)
    rows = _facts()
    first = rows[:10]
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    torch.manual_seed(seed)
    b6 = B6FastLayer()
    b10 = B10Readout()
    device = torch.device("cpu")

    same_winner = 0
    diff_winner = 0
    diffs: list[dict] = []

    for rec in first:
        v = stage1._b1a_b2a_b3(rec["teach"], device)
        spikes4 = latency_encode(v, 8, 1.0)
        lif5 = make_b5_lif(beta=0.9)
        mem5 = lif5.init_leaky()
        mem_f, _e = b6.init_state()
        acc1 = torch.zeros(1, 64)
        acc_f = torch.zeros(1, 64)
        c3_cumsum = torch.zeros(64)
        prev_broadcast = torch.zeros(64)

        for t in range(8):
            x4 = spikes4[t]
            s1, mem5 = lif5(x4, mem5)
            sf, mem_f = b6.step(s1, prev_broadcast, mem_f)
            acc1 = acc1 + s1
            acc_f = acc_f + sf
            c3_vec = x4.squeeze(0).abs()
            time_weight = 1.0 - t / 7.0
            c3_cumsum = c3_cumsum + time_weight * c3_vec.detach()

            # 现稿口径：C1/C2 累计、C3 瞬时
            scores_current = {
                "C1": _score(acc1.squeeze(0)),
                "C2": _score(acc_f.squeeze(0)),
                "C3": _score(c3_vec),
            }
            # 拟议口径d：三路统一用累计量打分
            scores_unified = {
                "C1": _score(acc1.squeeze(0)),
                "C2": _score(acc_f.squeeze(0)),
                "C3": _score(c3_cumsum),
            }
            winner_current = max(scores_current, key=lambda k: scores_current[k])
            winner_unified = max(scores_unified, key=lambda k: scores_unified[k])

            if winner_current == winner_unified:
                same_winner += 1
            else:
                diff_winner += 1
                diffs.append({
                    "t": t,
                    "winner_current": winner_current,
                    "winner_unified": winner_unified,
                    "scores_current": scores_current,
                    "scores_unified": scores_unified,
                })

    total = same_winner + diff_winner
    return {
        "seed": seed,
        "same_winner": same_winner,
        "diff_winner": diff_winner,
        "diff_rate": diff_winner / max(total, 1),
        "n_diffs_sample": diffs[:3],
    }


def main() -> int:
    seeds = list(SEEDS)
    results = [probe_one_seed(s) for s in seeds]
    rates = [r["diff_rate"] for r in results]
    payload = {
        "schema": "chendong-n0-score-fairness-probe-v0",
        "ok": True,
        "has_neural_substrate": False,
        "purpose": (
            "补选项d的严谨论证：真跑8拍循环，逐拍对比现稿打分口径(C1/C2累计、"
            "C3瞬时)跟拟议口径d(三路统一累计)选出的赢家是否一致。diff_rate高="
            "这条不公平实质影响结果，d值得优先做；diff_rate低=当前数据规模下"
            "不实质影响，d可以先搭着。诊断脚本，不改主干代码，不进gate判据。"
        ),
        "seeds": seeds,
        "results": results,
        "diff_rate_min": min(rates) if rates else None,
        "diff_rate_max": max(rates) if rates else None,
        "diff_rate_mean": (sum(rates) / len(rates)) if rates else None,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    # 默认 3 种子写原证据路径；扩样本时另写 -5seed，不覆盖旧证据。
    out_name = "n0-score-fairness-probe-latest.json" if len(seeds) == 3 else "n0-score-fairness-probe-5seed.json"
    out = OUTBOX / out_name
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
