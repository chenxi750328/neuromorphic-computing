#!/usr/bin/env bash
# 哈希 seed0 文案断点：快检 + 可选全量 phase2 复验（~108s）。不训练。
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
