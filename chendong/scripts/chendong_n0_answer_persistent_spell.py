#!/usr/bin/env python3
"""G3 已批写字旋钮 · 跨进程两阶段（全景§3）。

进程1：`_run_protocol(..., stop_after_phase1=True)` → 存阶段一盘（.pt）。
进程2：载入同盘 → `continue_answer_phase2` → 写 outbox json；**不覆盖**阶段一 .pt。

默认旋钮：80 遍、字频权重、对比 0.5、脉冲层、阶段二对比（`-w-ctr0.5-ctrspk-ctr2`）。
推进面，不是 FAST-LIVE 官方门；不翻 hasNeuralSubstrate。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from chendong_exam_facts import _facts
from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_answer_train import parse_spell_suffix
from chendong_n0_full_arch_train import _run_protocol, continue_answer_phase2
from s5_vocab import build_vocab

APPROVED_SPELL_SUFFIX = "-w-ctr0.5-ctrspk-ctr2"
DEFAULT_EPOCHS = 80


def spell_tail(front: str) -> str:
    return "-spell-hash" if front == "hash" else "-spell"


def ckpt_name(tag: str, seed: int, epochs: int, front: str) -> str:
    return f"n0-answer-persistent-{tag}-seed{seed}-e{epochs}{spell_tail(front)}.pt"


def outbox_name(tag: str, seed: int, epochs: int, front: str) -> str:
    return ckpt_name(tag, seed, epochs, front).replace(".pt", ".json")


def ckpt_path(root: Path, tag: str, seed: int, epochs: int, front: str) -> Path:
    return root / "chendong/data/body" / ckpt_name(tag, seed, epochs, front)


def outbox_path(root: Path, tag: str, seed: int, epochs: int, front: str) -> Path:
    return root / "chendong/data/outbox" / outbox_name(tag, seed, epochs, front)


def _knobs(root: Path, tag: str, seed: int, epochs: int, front: str, suffix: str, ckpt: Path) -> dict:
    k = parse_spell_suffix(suffix)
    return {
        "epochs": epochs,
        "class_weighted": k["class_weighted"],
        "contrast_w": k["contrast_w"],
        "contrast_level": k["contrast_level"],
        "contrast_stage2": k["contrast_stage2"],
        "extra_dim": k["extra_dim"],
        "front": front,
        "seed": seed,
        "phase1_ckpt": str(ckpt.relative_to(root)),
    }


def run_phase1(
    root: Path,
    tag: str,
    seed: int,
    epochs: int,
    front: str,
    suffix: str,
    *,
    force: bool,
) -> Path:
    ckpt = ckpt_path(root, tag, seed, epochs, front)
    if ckpt.is_file() and not force:
        raise SystemExit(f"refuse overwrite phase1 ckpt (use --force): {ckpt}")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    rows = _facts()
    first, second = rows[:10], rows[10:]
    vocab = build_vocab([r["teach"] for r in rows])
    k = parse_spell_suffix(suffix)
    bundle = _run_protocol(
        seed,
        vocab,
        first,
        second,
        front,
        epochs=epochs,
        stop_after_phase1=True,
        class_weighted=k["class_weighted"],
        extra_dim=k["extra_dim"],
        aux_detach=k["aux_detach"],
        contrast_w=k["contrast_w"],
        contrast_margin=k["contrast_margin"],
        contrast_tau=k["contrast_tau"],
        contrast_level=k["contrast_level"],
        contrast_stage2=k["contrast_stage2"],
        idf_pow=k["idf_pow"],
        slot_extra=k["slot_extra"],
        slot_k=k["slot_k"],
    )
    assert bundle.get("phase_done") == 1
    torch.save(bundle, ckpt)
    return ckpt


def run_phase2(
    root: Path,
    tag: str,
    seed: int,
    epochs: int,
    front: str,
    suffix: str,
    *,
    force: bool,
) -> dict:
    ckpt = ckpt_path(root, tag, seed, epochs, front)
    out = outbox_path(root, tag, seed, epochs, front)
    if out.is_file() and not force:
        raise SystemExit(f"refuse overwrite outbox (use --force): {out}")
    if not ckpt.is_file():
        raise SystemExit(f"missing phase1 ckpt: {ckpt}")
    mtime_before = ckpt.stat().st_mtime
    rows = _facts()
    first, second = rows[:10], rows[10:]
    vocab = build_vocab([r["teach"] for r in rows])
    resume = torch.load(ckpt, map_location="cpu", weights_only=False)
    if resume.get("phase_done") != 1:
        raise SystemExit("ckpt is not a phase-1 bundle")
    p2 = continue_answer_phase2(resume, vocab, first, second)
    assert ckpt.stat().st_mtime == mtime_before, "phase2 must not mutate phase1 ckpt"

    k = parse_spell_suffix(suffix)
    six = p2.get("six_checks") or {}
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": outbox_name(tag, seed, epochs, front).replace(".json", ""),
        "has_neural_substrate": False,
        "official_gate": False,
        "note": (
            "写字路径两个进程，已批旋钮："
            f"{epochs}遍、字频权重、对比{k['contrast_w']}、"
            f"{'脉冲' if k['contrast_level'] == 'spike' else '电流'}层、"
            f"阶段二也加对比、{'哈希' if front == 'hash' else '字表'}、种子{seed}。"
            "只载入已有阶段一盘，不重跑阶段一，不覆盖该盘。推进面。六条未齐则三数不出。"
        ),
        "knobs": _knobs(root, tag, seed, epochs, front, suffix, ckpt),
        "exam_first": p2["exam_first"],
        "exam_second": p2["exam_second"],
        "retest_first": p2["retest_first"],
        "all_six": six.get("all_six"),
        "FAST-LIVE": six.get("FAST-LIVE"),
        "six_checks": six,
        "surprise_phase2": p2.get("surprise_phase2"),
        "replayed_first_ten": p2.get("replayed_first_ten", False),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    k = parse_spell_suffix(suffix)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"outbox": str(out.relative_to(root)), "ckpt": str(ckpt.relative_to(root)), **payload}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="G3 写字旋钮跨进程：阶段一存盘 / 阶段二 continue_answer_phase2")
    ap.add_argument("--phase", choices=("1", "2", "both"), default="2",
                    help="1=只写阶段一盘；2=只跑阶段二（默认，文案断点）；both=两进程串行")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--front", choices=("char", "hash"), default="hash")
    ap.add_argument("--tag", default=None, help="YYYYMMDD；默认 G3 证据日（跟 spell-hash 断点盘）")
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--suffix", default=APPROVED_SPELL_SUFFIX)
    ap.add_argument("--force", action="store_true", help="允许覆盖已有 ckpt/outbox")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    tag = args.tag or resolve_g3_evidence_tag(root)
    if args.phase in ("1", "both"):
        p1 = run_phase1(root, tag, args.seed, args.epochs, args.front, args.suffix, force=args.force)
        print(json.dumps({"phase1_ckpt": str(p1.relative_to(root))}, ensure_ascii=False))
    if args.phase in ("2", "both"):
        summary = run_phase2(
            root, tag, args.seed, args.epochs, args.front, args.suffix, force=args.force
        )
        print(json.dumps(
            {
                "phase2_outbox": summary["outbox"],
                "exam_first": summary["exam_first"],
                "exam_second": summary["exam_second"],
                "retest_first": summary["retest_first"],
                "FAST-LIVE": summary["FAST-LIVE"],
            },
            ensure_ascii=False,
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
