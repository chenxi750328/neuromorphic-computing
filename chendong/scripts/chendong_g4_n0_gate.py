#!/usr/bin/env python3
"""G4 当前门：挂在目标网 N0 上。改完权重要比不改好。

不用回放过门。不翻 hasNeuralSubstrate。不认数字、不用 O34。
旧床 O5/O34 仍由 neuro-g3g4g5-goal-gate 守，不当本门完成声明。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _paths import OUTBOX
from chendong_exam_facts import _acc, _facts, _train
from s5_checkpoint import weight_digest
from s5_substrate import SmallLifReadout

OUT = OUTBOX / "g4-n0-gate-latest.json"
EXAM_JSON = OUTBOX / "exam-facts-latest.json"


def _num(row: dict, *keys: str) -> float:
    for key in keys:
        if key in row and row[key] is not None:
            return float(row[key])
    return 0.0


def judge_n0(
    update: dict,
    no_train: dict,
    weight_changed: bool,
    replay: dict | None = None,
) -> dict:
    del replay  # 回放不许进过门
    exam_u = _num(update, "exam_first")
    exam_n = _num(no_train, "exam_first")
    re_u = _num(update, "retest_first")
    re_n = _num(no_train, "retest_first", "retest_first_after_second")
    exam_better = exam_u > exam_n
    retest_better = re_u > re_n
    changed = bool(weight_changed)
    return {
        "ok": changed and exam_better and retest_better,
        "exam_better": exam_better,
        "retest_better": retest_better,
        "weight_changed": changed,
        "exam_first_update": exam_u,
        "exam_first_no_train": exam_n,
        "retest_update": re_u,
        "retest_no_train": re_n,
        "has_neural_substrate": False,
        "object": "N0",
        "not_mnist": True,
        "not_o34": True,
    }


def _from_exam_json(path: Path) -> dict:
    blob = json.loads(path.read_text(encoding="utf-8"))
    arms = blob["arms"]
    judged = judge_n0(
        update=arms["update_weights"],
        no_train=arms["no_train"],
        weight_changed=bool(blob.get("weight_changed")),
    )
    judged["source"] = str(path)
    judged["weight_digest"] = blob.get("weight_digest")
    return judged


def _run(device_name: str, epochs: int, seed: int = 0) -> dict:
    import torch

    device = torch.device(device_name)
    rows = _facts()
    first, second = rows[:10], rows[10:]
    n_cls = 20

    def fresh():
        torch.manual_seed(seed)
        net = SmallLifReadout(n_cls=n_cls).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        return net, opt

    net_a, _ = fresh()
    no_train = {
        "exam_first": _acc(net_a, first, "exam", device),
        "exam_second": _acc(net_a, second, "exam", device),
        "retest_first": _acc(net_a, first, "exam", device),
    }

    net_c, opt_c = fresh()
    digest0 = weight_digest(net_c)
    _train(net_c, opt_c, first, "teach", device, epochs)
    exam_first = _acc(net_c, first, "exam", device)
    _train(net_c, opt_c, second, "teach", device, epochs)
    update = {
        "exam_first": exam_first,
        "exam_second": _acc(net_c, second, "exam", device),
        "retest_first": _acc(net_c, first, "exam", device),
    }
    digest1 = weight_digest(net_c)
    judged = judge_n0(update=update, no_train=no_train, weight_changed=digest0 != digest1)
    judged["source"] = "run"
    judged["seed"] = seed
    judged["device"] = str(device)
    judged["weight_digest"] = digest1
    judged["arms"] = {"no_train": no_train, "update_weights": update}
    return judged


def _many(per_seed: list[dict]) -> dict:
    """多 seed 聚合：官方门判据（改权重 > 不改 且 回考 > 不改）是否逐种子成立。

    不改单种子门禁文件；本函数只用于旁证报告（稳健性），不写 OUT。
    判据与 judge_n0 完全一致：每个种子单独判，看是否 5/5 或 N/N 都过。
    """
    n_ok = sum(1 for r in per_seed if r.get("ok"))
    n = len(per_seed)
    exam_gaps = [r["exam_first_update"] - r["exam_first_no_train"] for r in per_seed]
    retest_gaps = [r["retest_update"] - r["retest_no_train"] for r in per_seed]
    return {
        "ok": n_ok == n,  # 多种子全过才算「稳健」
        "n_seeds": n,
        "n_ok": n_ok,
        "seed_ok": [
            {"seed": r.get("seed"), "ok": r.get("ok"),
             "exam_better": r.get("exam_better"), "retest_better": r.get("retest_better")}
            for r in per_seed
        ],
        "exam_first_update_mean": sum(r["exam_first_update"] for r in per_seed) / n,
        "exam_first_no_train_mean": sum(r["exam_first_no_train"] for r in per_seed) / n,
        "retest_update_mean": sum(r["retest_update"] for r in per_seed) / n,
        "retest_no_train_mean": sum(r["retest_no_train"] for r in per_seed) / n,
        "exam_gap_min": min(exam_gaps),
        "retest_gap_min": min(retest_gaps),
        "weight_changed_all": all(r.get("weight_changed") for r in per_seed),
        "object": "N0",
        "not_mnist": True,
        "not_o34": True,
        "has_neural_substrate": False,
        "source": "run",
        "seeds": [r.get("seed") for r in per_seed],
        "per_seed": per_seed,
    }


def write_out(payload: dict, dest: Path = OUT) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "schema": "chendong-g4-n0-gate-v0",
        **payload,
        "note": "当前 G4 门挂 N0。旧 O5/O34 另守。过门 ≠ 有基底。不许回放刷分。",
    }
    dest.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="G4 门改挂 N0")
    ap.add_argument("--from-json", type=Path, default=None)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument(
        "--seeds",
        default="",
        help="逗号分隔多种子（如 0,1,2,3,4）；留空=单种子 seed 0，行为与旧版一致。"
        "多种子时每个种子各跑一臂，落盘含 seeds[]，便于按项目惯例做 5 种子稳健性旁证。",
    )
    args = ap.parse_args(argv)

    if args.seeds:
        seeds = [int(x) for x in args.seeds.split(",")]
    else:
        seeds = [0]

    if args.run:
        if len(seeds) == 1:
            payload = _run(args.device, args.epochs, seed=seeds[0])
        else:
            if args.out == OUT:
                raise SystemExit(
                    "多种子（--seeds）会覆盖官方门禁文件 OUT；请显式 --out <旁证文件>，"
                    "官方门仍由单种子 --run 单独刷。"
                )
            per_seed = [_run(args.device, args.epochs, seed=s) for s in seeds]
            payload = _many(per_seed)
    else:
        src = args.from_json or EXAM_JSON
        payload = _from_exam_json(src)

    dest = write_out(payload, args.out)
    payload["out"] = str(dest)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.gate:
        return 0 if payload.get("ok") else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
