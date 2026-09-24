#!/usr/bin/env python3
"""N0 跨进程接着训（全景§3/§5 明确的下一刀，此前只有基建 s5_checkpoint.py，
从没有脚本真的"载入上次checkpoint→继续教→存回"——已确认的真缺口，本文件补上）。

跟 chendong_g4_n0_gate.py 用同一个网络定义（SmallLifReadout，G4 官方门认的
那张 N0），但那个门每次都 fresh() 重开、只为可复现的 A/B 判据，不是"活着的
陈东"。chendong_exam_facts.py 也存 checkpoint 但从不 load，每次照样重开。
chendong_s5_via_interface.py 的 load/save 是对的，但只在无标签的 observe
拍上跑过，step 一直停在 0，从没真的教过东西。

本文件：每次调用 = 一个"进程"，load 上次权重（没有就首次 seed=0 初始化）→
在 20 条事实上教 1 遍→存回→在 outbox 追加一行成长曲线（append，不覆盖）。
多次调用应看到 step 累加、weight_digest 变化、exam 分数的真实轨迹。

不改 chendong_g4_n0_gate.py（官方门不动）、不改 s5_encode.py / s5_substrate.py
/ s5_slow_fast.py / chendong_pack_jia.py。不翻 hasNeuralSubstrate。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from _paths import DATA, OUTBOX
from chendong_exam_facts import _acc, _facts, _train
from s5_checkpoint import load_body, save_body, weight_digest
from s5_substrate import SmallLifReadout

DEFAULT_CKPT = DATA / "body/n0-persistent.pt"
CURVE = DATA / "n0-persistent-curve.jsonl"
N_CLS = 20
EPOCHS_PER_CALL = 1


def run_one_process(ckpt_path: Path, epochs: int = EPOCHS_PER_CALL, device_name: str = "cpu") -> dict:
    """跑"一个进程"：load（没有则首次初始化）→教→存回→返回本次快照。"""
    device = torch.device(device_name)
    rows = _facts()

    net = SmallLifReadout(n_cls=N_CLS).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)

    is_first_ever = not Path(ckpt_path).is_file()
    if is_first_ever:
        torch.manual_seed(0)  # 只有从未存在过 checkpoint 时才需要一个确定初值
        net = SmallLifReadout(n_cls=N_CLS).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        step_before = 0
    else:
        step_before, _meta = load_body(ckpt_path, net, opt)

    digest_before = weight_digest(net)
    exam_before = _acc(net, rows, "exam", device)

    _train(net, opt, rows, "teach", device, epochs)

    exam_after = _acc(net, rows, "exam", device)
    digest_after = weight_digest(net)
    step_after = step_before + epochs * len(rows)

    save_body(ckpt_path, net, opt, step_after, meta={"encode": "text", "n_cls": N_CLS})

    return {
        "is_first_ever_process": is_first_ever,
        "step_before": step_before,
        "step_after": step_after,
        "weight_digest_before": digest_before,
        "weight_digest_after": digest_after,
        "weight_changed_this_process": digest_before != digest_after,
        "exam_before": exam_before,
        "exam_after": exam_after,
        "n_facts": len(rows),
        "ckpt": str(ckpt_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="N0 跨进程接着训：每次调用是一个进程")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--epochs", type=int, default=EPOCHS_PER_CALL)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reset", action="store_true", help="删掉旧 checkpoint，重新首次初始化（谨慎用）")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if args.reset and ckpt_path.is_file():
        ckpt_path.unlink()

    result = run_one_process(ckpt_path, args.epochs, args.device)
    payload = {
        "schema": "chendong-n0-persistent-teach-v0",
        "ok": True,
        "has_neural_substrate": False,
        "object": "N0",
        "note": (
            "跨进程接着训：本次调用视为一个独立进程，load上次checkpoint继续教"
            "（没有则首次seed=0初始化），教完存回。多次调用应看到step累加、"
            "weight_digest变化、exam分数真实轨迹。这不是官方G4门（那个门仍"
            "fresh()重开做可复现A/B判据），是全景§3/§5要求的\"活着的陈东\"那条腿。"
        ),
        **result,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "n0-persistent-teach-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    CURVE.parent.mkdir(parents=True, exist_ok=True)
    with CURVE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
