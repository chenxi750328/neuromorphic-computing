#!/usr/bin/env python3
"""陈东 LearnCycle 钉钉：一条命令落 1 条 episode。默认无 LLM。teacher ≠ emit。"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from _paths import CHD_ROOT, EPISODES, NEURO_ROOT, OUTBOX

OBSERVE = Path(__file__).resolve().parent / "chendong_observe_m5.py"
S5_VIA = Path(__file__).resolve().parent / "chendong_s5_via_interface.py"

NOTE_NO_TEACHER = "无 LLM。老师渠道未接；emit 只是机械观察脚本。流水线 ≠ 神经基底。"
NOTE_WITH_TEACHER = "老师渠已接（代问一次；只记摘要不记正文）。老师 ≠ emit。流水线 ≠ 神经基底。"


def teacher_block(prompt: str) -> dict:
    """代问老师一次，返回写进 episode 的老师块（只记摘要，不记正文）。老师 ≠ emit。"""
    import chendong_ask_teacher as ask

    res = ask.ask_teacher(prompt)
    text = res.get("text") or ""
    ask.record_ask(res, prompt)  # 同步写 ask-log + 成长看板计数（按真实引擎）
    return {
        "asked": True,
        "ok": bool(res.get("ok")),
        "route": res.get("route"),
        "text_digest": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] if text else None,
        "text_len": res.get("text_len") or 0,
        "reason": res.get("reason"),
        "teacher_is_not_emit": True,
    }


def _s5_python() -> str:
    venv = NEURO_ROOT / ".venv/bin/python"
    if venv.is_file():
        return str(venv)
    return sys.executable


def attach_s5(stamp: dict, episode_id: str | None = None) -> dict:
    """经接口打一枪：原文进网、落盘。观察拍默认不 update。失败不翻 hasNeuralSubstrate。"""
    cmd = [_s5_python(), str(S5_VIA), "--encode", "text", "--no-update", "--device", "cpu"]
    if episode_id:
        cmd.extend(["--episode-id", episode_id])
    r = subprocess.run(
        cmd,
        cwd=str(S5_VIA.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    rec = {}
    if r.stdout.strip():
        rec = json.loads(r.stdout.strip().splitlines()[-1])
    stamp["s5"] = {
        "via": "chendong_s5_via_interface.py",
        "ok": r.returncode == 0 and bool(rec.get("ok")),
        "ops": rec.get("ops"),
        "write_source": rec.get("write_source"),
        "encode": rec.get("encode"),
        "episode_id": rec.get("episode_id"),
        "observe_digest": rec.get("observe_digest"),
        "ckpt": rec.get("ckpt"),
        "ckpt_step": rec.get("ckpt_step"),
        "persisted": rec.get("persisted"),
        "weight_digest": rec.get("weight_digest"),
        "wrote_episode": False,
        "has_neural_substrate": False,
        "stderr": (r.stderr or "")[-300:] if r.returncode != 0 else None,
    }
    return stamp


def main() -> int:
    ap = argparse.ArgumentParser(description="陈东 LearnCycle（默认 observe 无 LLM 轨）")
    ap.add_argument("--track", choices=["observe_no_llm"], default="observe_no_llm")
    ap.add_argument("--read", action="append", default=[], help="额外只读路径")
    ap.add_argument("--if-new-day", action="store_true", help="转给 observe：今日已活跃则跳过")
    ap.add_argument("--with-s5", action="store_true", help="兼容旧开关；现在默认接入")
    ap.add_argument("--no-s5", action="store_true", help="本拍不经 S5")
    ap.add_argument(
        "--teacher-prompt",
        default=None,
        help="给了就代问老师一次（选路+问；只记摘要）。默认不接，行为不变。",
    )
    args = ap.parse_args()

    cmd = [sys.executable, str(OBSERVE)]
    if args.if_new_day:
        cmd.append("--if-new-day")
    for p in args.read:
        cmd.extend(["--read", p])
    r = subprocess.run(cmd, cwd=str(OBSERVE.parent), check=False)
    if r.returncode != 0:
        return r.returncode

    lines = []
    last = None
    if EPISODES.is_file():
        lines = [ln for ln in EPISODES.read_text(encoding="utf-8").splitlines() if ln.strip()]
        last = json.loads(lines[-1]) if lines else None
    if last is None:
        print("no episode", file=sys.stderr)
        return 1
    teacher = None
    note = NOTE_NO_TEACHER
    if args.teacher_prompt:
        teacher = teacher_block(args.teacher_prompt)
        note = NOTE_WITH_TEACHER
    last["learn_cycle"] = {
        "command": "chendong_learn_cycle.py",
        "track": args.track,
        "teacher_is_not_emit": True,
        "teacher": teacher,
        "emit": last.get("executor"),
        "note": note,
    }
    lines[-1] = json.dumps(last, ensure_ascii=False)
    EPISODES.write_text("\n".join(lines) + "\n", encoding="utf-8")
    stamp = {
        "episodeId": last.get("id"),
        "learn_cycle": last["learn_cycle"],
        "teacher_is_not_emit": True,
        "has_neural_substrate": False,
    }
    if not args.no_s5:
        attach_s5(stamp, episode_id=last.get("id"))
        last["learn_cycle"]["s5"] = stamp.get("s5")
        lines[-1] = json.dumps(last, ensure_ascii=False)
        EPISODES.write_text("\n".join(lines) + "\n", encoding="utf-8")
    OUTBOX.mkdir(parents=True, exist_ok=True)
    (OUTBOX / f"{last.get('id')}-learn-cycle.json").write_text(
        json.dumps(stamp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stamp, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
