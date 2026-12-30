#!/usr/bin/env python3
"""全景 §3 机侧完成门禁（陈正共）。聊天转述不算。

G3：7 个日历活跃日 + L0 --gate 0 + 书面不含神经基底。禁止倒填。
G4：O5 写 0 读回 PASS + L1 hard k1_pass。不烧 PL。
G5：场景格有数或测不清 + E3 Lava 烟过。≠ 片上。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

NEURO = Path(__file__).resolve().parents[1]
CHD = NEURO / "chendong"
VC = Path(os.environ.get("VCOMPANY_ROOT", "/home/cx/vcompany"))
# 里程碑真源路径可配置（issue #11）：NEURO_MILESTONES 直指文件 > VCOMPANY_ROOT > 默认 vcompany 路径。
# 干净机器上没有该文件（promote 会返回 no_milestones，不崩）；测试对 live 盘断言须先跳过。
MILESTONES = Path(
    os.environ.get("NEURO_MILESTONES")
    or (VC / "data" / "neuromorphic-milestones.json")
)
GATE_LATEST = NEURO / "data" / "g3g4g5-goal-gate-latest.json"

GREEN_HEADLINE = "§3机侧门禁绿·G3=7日+L0+书面·G4 O34·G5测不清·WO未关"
GREEN_FOCUS = [
    "G3：活跃日≥7 + L0 + 书面不含神经基底（流水线≠网，禁266顶替）",
    "G4：O5 PASS + O34 k1_pass（不烧 PL、未交网）",
    "G5：场景格测不清 + Lava 烟过（≠片上、不下单）",
]


def _load(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _episodes_no_backfill(path: Path | None = None) -> dict:
    """底线「不倒填活跃日历」机械校验。

    只认日级：按文件顺序读 learning-episodes.jsonl，记录已见过的最大日，
    后续任何一条的日若早于该最大日即判「倒填」。同日内秒级逆序（并发写）不算。
    """
    path = path or (CHD / "data" / "learning-episodes.jsonl")
    if not path.is_file():
        return {"ok": True, "empty": True, "first_day": None, "last_day": None, "backward_at": None}
    max_day = ""
    first_day = None
    last_day = None
    backward_at = None
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        day = (rec.get("ts") or "")[:10]
        if len(day) != 10:
            continue
        if first_day is None:
            first_day = day
        last_day = day
        if day < max_day and backward_at is None:
            backward_at = {"line": i + 1, "day": day, "after_max_day": max_day}
        if day > max_day:
            max_day = day
    return {
        "ok": backward_at is None,
        "empty": False,
        "first_day": first_day,
        "last_day": last_day,
        "backward_at": backward_at,
    }


def check_g3() -> dict:
    metrics = _load(CHD / "data" / "growth-metrics.json")
    days = list(metrics.get("active_days") or [])
    written = CHD / "docs" / "交付声明_本交付不含神经基底_V0.md"
    text = written.read_text(encoding="utf-8") if written.is_file() else ""
    l0 = subprocess.run(
        [sys.executable, str(CHD / "scripts" / "chendong_l0_grade.py"), "--gate"],
        cwd=str(CHD),
        capture_output=True,
        text=True,
    )
    nb = _episodes_no_backfill()
    ok = (
        len(days) >= 7
        and l0.returncode == 0
        and "不含神经基底" in text
        and "266" in text
        and "不许顶替" in text
        and nb["ok"]
    )
    return {
        "id": "G3",
        "ok": ok,
        "active_days": days,
        "active_day_count": len(days),
        "l0_rc": l0.returncode,
        "written": written.is_file(),
        "no_frozen_net_claim": "不许顶替" in text,
        "no_backfill": nb["ok"],
        "no_backfill_detail": nb,
        "blocker": None if len(days) >= 7 else "need_next_calendar_day",
    }


def check_g4() -> dict:
    o5 = _load(NEURO / "docs" / "phase4_poc_evidence" / "fpga_o5_upd_zero_sim.json")
    l1 = _load(NEURO / "data" / "phase8" / "stdp_sim_metrics.json")
    o34 = _load(NEURO / "data" / "phase8" / "stdp_o34_coincidence_hard.json")
    seeds = o34.get("seeds_4000") or []
    live_k1 = bool(l1.get("k1_pass")) and l1.get("task_mode") == "coincidence"
    o34_k1 = bool(seeds) and all(bool(s.get("k1_pass")) for s in seeds)
    k1 = live_k1 or o34_k1
    src = "stdp_sim_metrics" if live_k1 else ("stdp_o34" if o34_k1 else "none")
    acc = l1.get("readout_acc") if live_k1 else (seeds[0].get("timing") if seeds else None)
    occ = l1.get("baseline_nearest_centroid_acc") if live_k1 else (seeds[0].get("occ") if seeds else None)
    # 【透明字段·additive】不改 ok 判据，只把「对哪个基线过」显式化：
    # 脚本 L584 对非 raster 读数只比 nearest_centroid；同文件 time_binned 基线更高。
    binned = l1.get("baseline_time_binned_acc") if live_k1 else None
    min_usable = l1.get("readout_min_usable_acc") if live_k1 else None
    ok = o5.get("result") == "PASS" and k1
    n0 = _load(CHD / "data" / "outbox" / "g4-n0-gate-latest.json")
    n0_side = {
        "ok": bool(n0.get("ok")),
        "object": n0.get("object") or "N0",
        "exam_better": n0.get("exam_better"),
        "retest_better": n0.get("retest_better"),
        "weight_changed": n0.get("weight_changed"),
        "has_neural_substrate": False,
        "missing": not bool(n0),
    }
    return {
        "id": "G4",
        "ok": ok,
        "o5": o5.get("result"),
        "k1_pass": k1,
        "k1_source": src,
        "task_mode": l1.get("task_mode") or ("coincidence" if o34_k1 else None),
        "readout_acc": acc,
        "baseline_occ": occ,
        "baseline_time_binned_acc": binned,
        "readout_min_usable_acc": min_usable,
        "k1_baseline_used": ("nearest_centroid" if live_k1 else ("o34_seed0_occ" if o34_k1 else None)),
        "k1_baseline_caveat": (
            "非 raster 读数只比 nearest_centroid（脚本 L584）；同文件 time_binned 基线更高，k1 是否过取决于基线口径"
            if live_k1 else None
        ),
        "current_object": "N0",
        "n0": n0_side,
    }


def check_g5() -> dict:
    lava = _load(NEURO / "runs" / "vendor-sim" / "e3_lava_smoke.json")
    scene = _load(NEURO / "runs" / "advantage-ladder" / "scene_unmeasured.json")
    cells = scene.get("cells") or []
    cells_ok = bool(cells) and all(
        c.get("verdict") in ("测不清", "持平", "更好", "更差") or c.get("value") is not None
        for c in cells
    )
    not_on_chip = "on_chip" in (lava.get("not") or [])
    ok = bool(lava.get("run_ok")) and cells_ok and not_on_chip
    return {
        "id": "G5",
        "ok": ok,
        "lava_ok": lava.get("run_ok"),
        "lava_version": lava.get("lava_version"),
        "not_on_chip": not_on_chip,
        "scene_cells": [(c.get("id"), c.get("verdict")) for c in cells],
    }


def build_report() -> dict:
    report = {"schema": "neuro-g3g4g5-goal-gate-v0", "g3": check_g3(), "g4": check_g4(), "g5": check_g5()}
    report["ok"] = all(report[k]["ok"] for k in ("g3", "g4", "g5"))
    return report


def write_latest(report: dict, path: Path | None = None) -> Path:
    dest = path or GATE_LATEST
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(report)
    payload["logged_at"] = datetime.now(timezone.utc).astimezone().isoformat()
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def promote_milestones(report: dict, path: Path | None = None) -> dict:
    """整门绿才改 milestones。未绿禁止改日数、禁止写假绿。"""
    dest = path or MILESTONES
    if not report.get("ok"):
        return {"promoted": False, "reason": "gate_not_ok"}
    if not dest.is_file():
        return {"promoted": False, "reason": "no_milestones"}
    ms = json.loads(dest.read_text(encoding="utf-8"))
    if ms.get("headline") == GREEN_HEADLINE:
        # 已绿后再 promote 会把人侧 focus 冲回已完成三项，小脑连环 wake
        return {"promoted": False, "reason": "already_promoted"}
    days = (report.get("g3") or {}).get("active_day_count")
    ms["headline"] = GREEN_HEADLINE
    ms["focus"] = list(GREEN_FOCUS)
    ms["updated"] = datetime.now(timezone.utc).astimezone().isoformat()
    evo = ((ms.get("chen_dong") or {}).get("evolution")) or []
    for item in evo:
        if item.get("id") == "SYS-M2":
            item["progress"] = f"episodes≥10; growth_7d=ok (active_days={days})"
    dest.write_text(json.dumps(ms, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"promoted": True, "headline": GREEN_HEADLINE, "days": days}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="全景 §3 机侧门禁")
    ap.add_argument("--write-latest", action="store_true")
    ap.add_argument("--promote-milestones", action="store_true",
                    help="仅当整门 ok 才改 milestones headline/focus；未绿是 no-op")
    args = ap.parse_args(argv)
    report = build_report()
    extra = {}
    if args.write_latest:
        extra["latest"] = str(write_latest(report))
    if args.promote_milestones:
        extra["promote"] = promote_milestones(report)
    out = dict(report)
    if extra:
        out["side_effects"] = extra
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
