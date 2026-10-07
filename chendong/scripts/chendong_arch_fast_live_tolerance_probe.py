#!/usr/bin/env python3
"""FAST-LIVE 容差诊断（只读）：给定盘上既有训练件，量化「官方零容差严格尺」的违反幅度。

目的：为 `docs/ops/FAST-LIVE判据容差_评审记录_V0.md` 的 4 个选项提供**数值**——
若给判据加容差 `eps`，各档要多大才能让全部种子过？读的是**既有 outbox 训练件**
（不重训、不改官方 `_six_checks`、不刷绿任何轮次）。

判据对齐（与官方 `chendong_n0_full_arch_train._six_checks._down` 同型）：
  严格尺 pass = len(v)>=2 and all(v[i] > v[i+1])
  容差尺 pass = len(v)>=2 and all(v[i] >= v[i+1] - eps)     # 逐遍，允许微升 <= eps
  弱尺   pass = v[-1] < v[0]                                  # 首末（旧探针口径）

不改 s5_* / chendong_n0_full_arch_train.py。不翻 hasNeuralSubstrate。
"""
from __future__ import annotations

import glob
import json
from datetime import datetime, timezone

from _paths import OUTBOX

DEFAULT_SOURCES = [
    OUTBOX / "n0-full-arch-train-latest.json",          # 官方默认跑，3 种子
    OUTBOX / "n0-full-arch-train-5seed.json",           # 5 种子
    OUTBOX / "n0-full-arch-persistent-5seed.json",      # 跨进程接着训 5 种子
]

ABS_EPS = [0.0, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
REL_EPS = [0.0, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]


def _find_six(obj):
    """递归找第一个含 surprise_epoch_means_phase1 的 dict（兼容 arch_live.six_checks 与顶层 six_checks）。"""
    if isinstance(obj, dict):
        if "surprise_epoch_means_phase1" in obj:
            return obj
        for v in obj.values():
            hit = _find_six(v)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for v in obj:
            hit = _find_six(v)
            if hit is not None:
                return hit
    return None


def _strict(vals: list[float]) -> bool:
    return len(vals) >= 2 and all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))


def _endpoint(vals: list[float]) -> bool:
    return len(vals) >= 2 and vals[-1] < vals[0]


def _pass_abs(vals: list[float], eps: float) -> bool:
    return len(vals) >= 2 and all(vals[i] >= vals[i + 1] - eps for i in range(len(vals) - 1))


def _pass_rel(vals: list[float], eps: float) -> bool:
    return len(vals) >= 2 and all(vals[i] >= vals[i + 1] * (1.0 - eps) for i in range(len(vals) - 1))


def _max_rise(vals: list[float]) -> float:
    """最大单步上升（<=0 表示严格逐遍下降）。"""
    if len(vals) < 2:
        return 0.0
    return max(vals[i + 1] - vals[i] for i in range(len(vals) - 1))


def _seed_report(source: str, seed, p1: list[float], p2: list[float]) -> dict:
    series = {"phase1": p1, "phase2": p2}
    p1_ok = _strict(p1)
    p2_ok = (_strict(p2) if p2 else True)  # 无阶段二序列时不另判（同官方）
    return {
        "source": source,
        "seed": seed,
        "phase1": [round(x, 6) for x in p1],
        "phase2": [round(x, 6) for x in p2] if p2 else None,
        "phase1_strict": p1_ok,
        "phase2_strict": p2_ok if p2 else None,
        "strict_pass": p1_ok and p2_ok,
        "endpoint_pass": all(_endpoint(v) for v in series.values() if v),
        "max_rise_phase1": round(_max_rise(p1), 6),
        "max_rise_phase2": round(_max_rise(p2), 6) if p2 else None,
        "max_rise_overall": round(max(_max_rise(p1), _max_rise(p2) if p2 else 0.0), 6),
    }


def _collect(source: str, doc: dict) -> list[dict]:
    out = []
    for r in doc.get("results", []):
        six = _find_six(r)
        if not six:
            continue
        p1 = six.get("surprise_epoch_means_phase1") or []
        p2 = six.get("surprise_epoch_means_phase2") or []
        out.append(_seed_report(source, r.get("seed"), list(p1), list(p2)))
    return out


def _all_pass(rows: list[dict], predicate) -> int:
    return sum(1 for r in rows if predicate(r))


def main() -> int:
    sources = [p for p in DEFAULT_SOURCES if p.exists()]
    extra = [__import__("pathlib").Path(p) for p in glob.glob(str(OUTBOX / "n0-full-arch-train-wgfix-*.json"))]
    for p in extra:
        if p not in sources:
            sources.append(p)

    rows: list[dict] = []
    for src in sources:
        doc = json.loads(src.read_text(encoding="utf-8"))
        rows.extend(_collect(src.name, doc))

    def with_abs(eps):
        return lambda r: _pass_abs(r["phase1"], eps) and (_pass_abs(r["phase2"], eps) if r["phase2"] else True)

    def with_rel(eps):
        return lambda r: _pass_rel(r["phase1"], eps) and (_pass_rel(r["phase2"], eps) if r["phase2"] else True)

    payload = {
        "schema": "chendong-arch-fast-live-tolerance-v0",
        "ok": True,
        "has_neural_substrate": False,
        "decides_complete_architecture": False,
        "read_only": True,
        "spec": "docs/ops/FAST-LIVE判据容差_评审记录_V0.md",
        "sources": [s.name for s in sources],
        "n_seed_runs": len(rows),
        "per_seed": rows,
        "tolerance_abs": {
            f"eps={e:g}": _all_pass(rows, with_abs(e)) for e in ABS_EPS
        },
        "tolerance_rel": {
            f"eps={e:g}": _all_pass(rows, with_rel(e)) for e in REL_EPS
        },
        "endpoint_pass_count": _all_pass(rows, lambda r: r["endpoint_pass"]),
        "note": (
            "只读诊断：读既有 outbox 训练件的逐遍惊喜序列，算各容差档下多少种子过。"
            "不改官方 _six_checks、不重训、不刷绿任何轮次。是否采纳某档容差=判据变更，留评审/裁示。"
        ),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "arch-fast-live-tolerance-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
