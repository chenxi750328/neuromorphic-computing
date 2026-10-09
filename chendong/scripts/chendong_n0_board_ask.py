"""看板提问：只读现检查点，考试前向，不教学、不存盘。"""
from __future__ import annotations

from pathlib import Path

import torch

from chendong_n0_full_arch_persistent import _build
from s5_arch_blackboard import Blackboard
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif

CKPT_NAME = "n0-full-arch-rerun-20260929-seed0-char.pt"
# 写字那一步练出来的整网（body + 字头一起）。看板要用它才写得出字，
# 09-29 那份 body 没有配过字头。这是推进面，不是官方门。
SPELL_CKPT = "n0-answer-spell-20261002-seed2-e80-prev-w-ctr0.5-ctrspk-ctr2.pt"
FALLBACK_CKPT = CKPT_NAME
_CACHE: dict | None = None
_HYDRATE_CACHE: dict | None = None


def _load_ckpt_blob(path) -> dict:
    """跨进程阶段一盘：内存里跑 continue_answer_phase2，不写盘。"""
    global _HYDRATE_CACHE
    import torch

    raw = torch.load(path, map_location="cpu", weights_only=False)
    if raw.get("phase_done") != 1:
        return raw
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if _HYDRATE_CACHE is not None and _HYDRATE_CACHE.get("key") == key:
        return _HYDRATE_CACHE["blob"]
    from chendong_exam_facts import _facts
    from chendong_n0_full_arch_train import continue_answer_phase2
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    p2 = continue_answer_phase2(
        raw, vocab, rows[:10], rows[10:], return_inference_state=True
    )
    blob = p2["inference_blob"]
    _HYDRATE_CACHE = {"key": key, "blob": blob}
    return blob


def _resolve_body_ckpt(ckpt: str):
    from _paths import DATA

    raw = Path(ckpt)
    if raw.is_file():
        return raw.resolve(), raw.name
    short = ckpt.split("/")[-1] if "/" in ckpt else ckpt
    path = DATA / "body" / short
    if path.is_file():
        return path, short
    path = DATA / "body" / ckpt
    if path.is_file():
        return path, short
    fb = DATA / "body" / FALLBACK_CKPT
    return fb, FALLBACK_CKPT


def _net(seed: int = 0, ckpt: str = SPELL_CKPT) -> dict:
    global _CACHE
    path, ckpt = _resolve_body_ckpt(ckpt)
    if ckpt == FALLBACK_CKPT and not path.is_file():
        from _paths import DATA

        path = DATA / "body" / FALLBACK_CKPT
    if _CACHE is not None and _CACHE["seed"] == seed and _CACHE["ckpt"] == ckpt:
        return _CACHE
    blob = _load_ckpt_blob(path)
    rows, stage1, b6, b10, b14, b15, _opt_wp, _opt_wh = _build(seed, blob.get("front", "char"))
    stage1.load_state_dict(blob["stage1"])
    b6.load_state_dict(blob["b6"])
    b10.load_state_dict(blob["b10"])
    b14.load_state_dict(blob["b14"])
    b15.load_state_dict(blob["b15"])
    stage1.eval()
    head = None
    if "answer_head" in blob and "symbols" in blob:
        from s5_answer import AnswerReadout

        head = AnswerReadout(blob["symbols"], extra_dim=int(blob.get("extra_dim", 0)))
        head.load_state_dict(blob["answer_head"])
        head.eval()
    _CACHE = {
        "seed": seed,
        "path": path,
        "ckpt": ckpt,
        "rows": rows,
        "stage1": stage1,
        "b6": b6,
        "b10": b10,
        "b14": b14,
        "b15": b15,
        "head": head,
    }
    return _CACHE


def board_ckpt_load_meta() -> dict:
    """`_net` 跑过以后才有；阶段一盘会先内存 phase2 hydration。"""
    if _CACHE is None:
        return {}
    return {
        "resolved_body_ckpt": _CACHE.get("ckpt"),
        "phase2_hydrated_from_phase1_ckpt": _HYDRATE_CACHE is not None,
    }


def _answer_head(rows: list[dict], seed: int = 0, ckpt: str = SPELL_CKPT):
    """拿整网里那份字头。没有就只认字表、现起一个（写不出真字，调用方要照实标）。"""
    net = _net(seed, ckpt)
    if net["head"] is not None:
        return net["head"]
    from s5_answer import AnswerReadout, answer_symbols

    head = AnswerReadout(answer_symbols(rows), extra_dim=64)
    head.eval()
    return head


def ask(text: str, seed: int = 0, ckpt: str = SPELL_CKPT) -> dict:
    """把一句问话送进现检查点。teach=False。网按拍写出一串字，这就是答案。"""
    question = (text or "").strip()
    if not question:
        raise ValueError("empty question")
    net = _net(seed, ckpt)
    rows = net["rows"]
    device = torch.device("cpu")
    v = net["stage1"]._b1a_b2a_b3(question, device)
    head = net["head"] if net["head"] is not None else _answer_head(rows, seed, ckpt)
    with torch.no_grad():
        out = run_outer_loop(
            v,
            net["b6"],
            net["b10"],
            net["b14"],
            net["b15"],
            lambda: make_b5_lif(beta=0.9),
            Blackboard(),
            y=None,
            teach=False,
            k_loop=6,
            answer_head=head,
        )
    spelled = out["answer_text"]
    matched = next((r for r in rows if question in (r["exam"], r["teach"])), None)
    gold = None if matched is None else matched["answer"]
    return {
        "question": question,
        "answer": spelled,
        "on_sheet": matched is not None,
        "hit": bool(matched is not None and spelled == gold),
        "gold_answer": gold,
        "gold_label": None if matched is None else int(matched["label"]),
        "stop_reason": out["stop_reason"],
        "k_stop": int(out["k_stop"]),
        "checkpoint": net["ckpt"],
        "trained_head": net["head"] is not None,
        "teach": False,
        "note": "网按拍把字写出来。写出来的这串字就是答案，不是类别号。",
    }


def exam_sheet() -> list[dict]:
    rows = _net()["rows"]
    return [
        {"label": int(r["label"]), "exam": r["exam"], "answer": r["answer"]}
        for r in rows
    ]
