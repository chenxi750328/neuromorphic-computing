#!/usr/bin/env bash
# G3 跨进程写字（哈希+字表 seed0–4）断点快检 + 可选哈希 seed0 phase2 全量复验（~108s）。不训练。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${ROOT}/.venv/bin/python"
DIR="${ROOT}/chendong/scripts"
"${PY}" "${DIR}/chendong_n0_hash_seed0_breakpoint_confirm.py"
"${PY}" "${DIR}/chendong_n0_hash_seed_group_breakpoint_confirm.py"
"${PY}" "${DIR}/chendong_n0_char_seed0_breakpoint_confirm.py"
"${PY}" "${DIR}/chendong_n0_char_seed_group_breakpoint_confirm.py"
if [[ "${1:-}" == "--full-phase2-verify" ]]; then
  "${PY}" "${DIR}/chendong_n0_hash_seed0_phase2_verify.py"
fi
"${PY}" "${DIR}/chendong_n0_g3_evidence_rollup.py"
TAG="$(date +%Y%m%d)"
"${PY}" - <<PY
import json
from pathlib import Path
root = Path("${ROOT}")
rollup = json.loads(
    (root / "chendong/data/outbox/n0-g3-evidence-rollup-${TAG}.json").read_text(encoding="utf-8")
)
g = rollup.get("g3_goal_hash_seed0_breakpoint") or {}
print(
    json.dumps(
        {
            "goal_hash_seed0_breakpoint_ok": g.get("goal_breakpoint_ok"),
            "xprocess_breakpoints_all_confirmed": rollup.get("g3_xprocess_breakpoints_all_confirmed"),
            "train_path": g.get("train_path"),
        },
        ensure_ascii=False,
    )
)
PY
