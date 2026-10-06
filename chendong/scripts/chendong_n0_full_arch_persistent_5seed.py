#!/usr/bin/env python3
"""完备架构「跨进程接着训」· 5 种子稳健性旁证（推进面）。

背景：`chendong_n0_full_arch_persistent.py` 是 G3「N0 跨进程接着训」的落地脚本，
一次调用只跑一相（进程1教前10+Fisher+存；进程2载入同网、冻旧行、教后10+EWC），
`main()` 默认 seed=0、写 `n0-full-arch-persistent-latest.json`——即**官方件=单种子**。

本脚本按项目 5 种子惯例补旁证：对 seeds 0–4 各用**独立临时 ckpt**（跑完删，不碰官方件
`data/body/n0-full-arch-persistent.pt`）跑满两相，另写 `n0-full-arch-persistent-5seed.json`。
**不覆盖官方件、不写官方 ckpt、不是官方门、不翻基底（hasNeuralSubstrate 恒 false）。**
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from _paths import OUTBOX
from chendong_n0_full_arch_persistent import run_full_arch_phase

FIELDS = (
    "exam_second",
    "retest_first",
    "diag_exam_first",
    "diag_exam_second",
    "diag_retest_first",
    "six_checks",
    "fc_old_rows_digest_before",
    "fc_old_rows_digest_after",
    "replayed_first_ten",
    "weight_changed_this_process",
    "scores_are_a_pass",
    "step_before",
    "step_after",
)


def _run_one(seed: int, epochs: int, front: str) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"pers-{front}-seed{seed}-") as td:
        ck = Path(td) / "body.pt"
        run_full_arch_phase(ck, epochs, seed=seed, front=front)  # 相一
        r = run_full_arch_phase(ck, epochs, seed=seed, front=front)  # 相二
    out = {"seed": seed, "front": front}
    for k in FIELDS:
        out[k] = r.get(k)
    out["old_rows_frozen"] = out["fc_old_rows_digest_before"] == out["fc_old_rows_digest_after"]
    return out


def _summary(results: list[dict]) -> dict:
    def col(k):
        return [r[k] for r in results if isinstance(r.get(k), (int, float))]
    def mean(k):
        v = col(k)
        return round(statistics.mean(v), 4) if v else None
    return {
        "n_seeds": len(results),
        "retest_first_mean": mean("retest_first"),
        "exam_second_mean": mean("exam_second"),
        "retest_first_values": [r.get("retest_first") for r in results],
        "exam_second_values": [r.get("exam_second") for r in results],
        "diag_retest_first_values": [r.get("diag_retest_first") for r in results],
        "diag_exam_second_values": [r.get("diag_exam_second") for r in results],
        "n_gate_published": sum(1 for r in results if r.get("exam_second") is not None),
        "six_checks_by_seed": [
            {"seed": r["seed"], "all_six": (r.get("six_checks") or {}).get("all_six"),
             "failing": [k for k, v in (r.get("six_checks") or {}).items()
                         if k != "all_six" and v is False]}
            for r in results
        ],
        "n_old_rows_frozen": sum(1 for r in results if r.get("old_rows_frozen")),
        "n_replayed_first_ten": sum(1 for r in results if r.get("replayed_first_ten")),
        "n_weight_changed": sum(1 for r in results if r.get("weight_changed_this_process")),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="完备架构跨进程接着训 · 5 种子旁证")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--front", default="char")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip() != ""]
    results = []
    for seed in seeds:
        row = _run_one(seed, args.epochs, args.front)
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    payload = {
        "schema": "chendong-n0-full-arch-persistent-5seed-v0",
        "ok": True,
        "has_neural_substrate": False,
        "object": "N0-full-arch",
        "official_gate": False,
        "note": (
            "推进面：跨进程接着训 5 种子旁证。每种子独立临时 ckpt、跑完删；"
            "不覆盖官方件、不写官方 ckpt。默认单种子行为（main()）不变。"
        ),
        "epochs": args.epochs,
        "front": args.front,
        "seeds": seeds,
        "results": results,
        "summary": _summary(results),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    dest = OUTBOX / "n0-full-arch-persistent-5seed.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", dest, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
