#!/usr/bin/env python3
"""门禁 M：新造事实、换问法、三组对照。不用 19 条旧 episode。不翻基底。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from _paths import CHD_ROOT, DATA, OUTBOX
from s5_checkpoint import load_body, save_body, weight_digest
from s5_encode import encode_text
from s5_substrate import SmallLifReadout

FACTS = CHD_ROOT / "data/exam-facts-v0.jsonl"
DEFAULT_CKPT = DATA / "body/facts-body.pt"
CURVE = DATA / "learning-curve.jsonl"


def _facts() -> list[dict]:
    return [json.loads(ln) for ln in FACTS.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _notes_guess(q: str, rows: list[dict]) -> int:
    best, score = 0, -1
    for rec in rows:
        overlap = len(set(q) & set(rec["teach"]))
        if overlap > score:
            best, score = int(rec["label"]), overlap
    return best


def _acc(net, rows: list[dict], field: str, device: torch.device) -> float:
    if not rows:
        return 0.0
    hit = 0
    net.eval()
    with torch.no_grad():
        for rec in rows:
            x = encode_text(rec[field], 128, device)
            net.write(x)
            pred = int(net.read().argmax(dim=-1).item())
            if pred == int(rec["label"]):
                hit += 1
    return hit / len(rows)


def _train(net, opt, rows: list[dict], field: str, device: torch.device, epochs: int) -> float:
    last = 0.0
    net.train()
    for _ in range(epochs):
        for rec in rows:
            x = encode_text(rec[field], 128, device)
            y = torch.tensor([int(rec["label"])], device=device)
            net.write(x)
            last = net.update(y, opt)
    return last


def main() -> int:
    ap = argparse.ArgumentParser(description="陈东事实考场三臂")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--teach-n", type=int, default=10)
    args = ap.parse_args()

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    rows = _facts()
    first, second = rows[: args.teach_n], rows[args.teach_n :]
    n_cls = 20

    def fresh():
        torch.manual_seed(0)
        net = SmallLifReadout(n_cls=n_cls).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        return net, opt

    # 臂1：不训练
    net_a, _ = fresh()
    no_train = {
        "exam_first": _acc(net_a, first, "exam", device),
        "exam_second": _acc(net_a, second, "exam", device),
        "retest_first_after_second": _acc(net_a, first, "exam", device),
    }

    # 臂2：只翻笔记（字符重叠检索），不改权
    notes = {
        "exam_first": sum(1 for r in first if _notes_guess(r["exam"], first) == r["label"]) / len(first),
        "exam_second": sum(1 for r in second if _notes_guess(r["exam"], second) == r["label"]) / len(second),
        "retest_first_after_second": sum(
            1 for r in first if _notes_guess(r["exam"], first + second) == r["label"]
        )
        / len(first),
        "touched_weights": False,
    }

    # 臂3：真改权重。先教前10，考；再教后10，回考前10。
    net_c, opt_c = fresh()
    _train(net_c, opt_c, first, "teach", device, args.epochs)
    after_first = {
        "exam_first": _acc(net_c, first, "exam", device),
        "teach_first": _acc(net_c, first, "teach", device),
    }
    digest_mid = weight_digest(net_c)
    _train(net_c, opt_c, second, "teach", device, args.epochs)
    after_second = {
        "exam_second": _acc(net_c, second, "exam", device),
        "retest_first": _acc(net_c, first, "exam", device),
        "teach_second": _acc(net_c, second, "teach", device),
    }
    save_body(
        args.ckpt,
        net_c,
        opt_c,
        step=args.epochs * len(rows),
        meta={"encode": "text", "n_cls": n_cls, "facts": "exam-facts-v0"},
    )

    payload = {
        "schema": "chendong-exam-facts-v0",
        "ok": True,
        "has_neural_substrate": False,
        "used_old_episodes": False,
        "facts": str(FACTS),
        "n_facts": len(rows),
        "device": str(device),
        "ckpt": args.ckpt,
        "weight_digest": weight_digest(net_c),
        "weight_changed": digest_mid != weight_digest(net_c),
        "arms": {
            "no_train": no_train,
            "notes_only": notes,
            "update_weights": {**after_first, **after_second},
        },
        "note": "基线。真改权重组今天仍可能接近零分。不翻基底。",
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "exam-facts-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    CURVE.parent.mkdir(parents=True, exist_ok=True)
    with CURVE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
