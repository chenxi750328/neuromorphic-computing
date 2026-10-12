"""只读诊断：阶段二惊讶为什么不逐遍下降。

载入已有阶段一盘，跑两臂阶段二，不存盘：
- as_approved：盘里记的旋钮原样（阶段二也走对比）。
- no_ctr_stage2：只在本诊断里关掉阶段二对比，看回升是否来自那一步。
不改 τ/λ/FAST-LIVE，不当新旋钮。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from chendong_exam_facts import _facts
from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_full_arch_train import continue_answer_phase2
from s5_vocab import build_vocab


def phase1_ckpt_path(seed: int, root: Path | None = None, tag: str | None = None) -> Path:
    root = root or Path(__file__).resolve().parents[2]
    tag = tag or resolve_g3_evidence_tag(root)
    return root / f"chendong/data/body/n0-answer-persistent-{tag}-seed{seed}-e80-spell-hash.pt"


def surprise_outbox_path(root: Path, tag: str, seed: int) -> Path:
    return root / f"chendong/data/outbox/n0-phase2-surprise-probe-{tag}-seed{seed}.json"


def _first_rise(vals: list[float]) -> int | None:
    for i in range(len(vals) - 1):
        if vals[i + 1] >= vals[i]:
            return i + 1
    return None


def _arm(resume: dict, vocab, first, second, contrast_stage2: bool) -> dict:
    blob = dict(resume)
    blob["contrast_stage2"] = contrast_stage2
    out = continue_answer_phase2(blob, vocab, first, second)
    s = [float(x) for x in out["surprise_phase2"]]
    return {
        "contrast_stage2": contrast_stage2,
        "exam_first": out["exam_first"],
        "exam_second": out["exam_second"],
        "retest_first": out["retest_first"],
        "FAST-LIVE": out["FAST-LIVE"],
        "surprise_phase2": s,
        "first_rise_epoch": _first_rise(s),
        "n_rises": sum(1 for i in range(len(s) - 1) if s[i + 1] >= s[i]),
        "min_epoch": int(min(range(len(s)), key=s.__getitem__)) if s else None,
        "first": s[0] if s else None,
        "min": min(s) if s else None,
        "last": s[-1] if s else None,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    seed = int(os.environ.get("N0_SEED", "0"))
    ckpt = phase1_ckpt_path(seed, root)
    mtime = ckpt.stat().st_mtime
    rows = _facts()
    first, second = rows[:10], rows[10:]
    vocab = build_vocab([r["teach"] for r in rows])
    arms = []
    for flag in (True, False):
        resume = torch.load(ckpt, map_location="cpu", weights_only=False)
        if resume.get("phase_done") != 1:
            raise SystemExit("not a phase-1 bundle")
        arms.append(_arm(resume, vocab, first, second, flag))
        print("ARM_DONE", flag, json.dumps({k: v for k, v in arms[-1].items() if k != "surprise_phase2"}), flush=True)
    assert ckpt.stat().st_mtime == mtime
    tag = resolve_g3_evidence_tag(root)
    payload = {
        "schema": f"n0-phase2-surprise-probe-{tag}",
        "official_gate": False,
        "has_neural_substrate": False,
        "note": "只读阶段一盘，两臂阶段二都不存盘。关阶段二对比只是诊断臂，不是新旋钮。不改 τ/λ/FAST-LIVE。",
        "seed": seed,
        "phase1_ckpt": str(ckpt.relative_to(root)),
        "arms": arms,
    }
    out = surprise_outbox_path(root, tag, seed)
    if out.exists():
        raise SystemExit(f"refuse overwrite {out}")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SURPRISE_PROBE_DONE", out.relative_to(root), flush=True)


if __name__ == "__main__":
    main()
