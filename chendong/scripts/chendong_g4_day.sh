#!/usr/bin/env bash
# G4 推进面日链：字向量只读 acc + 旧床 L0/L1 旁路（不烧 PL、不训整网 spell）。
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${ROOT}/.venv/bin/python"
bash "${DIR}/chendong_g4_embed_day.sh"
bash "${DIR}/chendong_g4_l0_l1_day.sh"
TAG="$(date +%Y%m%d)"
"${PY}" - <<PY
import json
from pathlib import Path
root = Path("${ROOT}")
ob = root / "chendong/data/outbox"
embed = {}
for label in ("naive", "ewc"):
    p = ob / f"n0-embed-acc-${TAG}-{label}.json"
    if p.is_file():
        b = json.loads(p.read_text(encoding="utf-8"))
        embed[label] = {
            "exam_first": b.get("exam_first"),
            "exam_second": b.get("exam_second"),
            "retest_first": b.get("retest_first"),
            "acc_only": b.get("acc_only"),
            "weight_changed_this_process": b.get("weight_changed_this_process"),
        }
l0_l1 = None
lp = ob / "l0-l1-probe-latest.json"
if lp.is_file():
    b = json.loads(lp.read_text(encoding="utf-8"))
    arms = b.get("arms") or {}
    l0_l1 = {
        "L0_seed0": (arms.get("L0") or [{}])[0],
        "L1_seed0": (arms.get("L1") or [{}])[0],
    }
print(
    json.dumps(
        {
            "g4_day_chain": {"embed_acc": embed, "l0_l1_oldbed": l0_l1},
            "official_gate": False,
        },
        ensure_ascii=False,
    )
)
PY
