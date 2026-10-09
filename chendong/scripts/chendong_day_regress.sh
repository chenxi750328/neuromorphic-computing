#!/usr/bin/env bash
# 当日 G3 探针单测 + G4 字向量只读 acc + G3 一页 rollup 刷新（不训练）。
# G4 段末 stdout 含 g4_embed_acc_day JSON（推进面，非官方门）。
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${DIR}/../.." && pwd)"
bash "${DIR}/chendong_g3_day_regress.sh"
"${ROOT}/.venv/bin/python" "${DIR}/chendong_n0_hash_seed0_breakpoint_confirm.py"
"${ROOT}/.venv/bin/python" "${DIR}/chendong_n0_hash_seed_group_breakpoint_confirm.py"
"${ROOT}/.venv/bin/python" "${DIR}/chendong_n0_char_seed0_breakpoint_confirm.py"
"${ROOT}/.venv/bin/python" "${DIR}/chendong_n0_char_seed_group_breakpoint_confirm.py"
bash "${DIR}/chendong_g4_day.sh"
"${ROOT}/.venv/bin/python" -m pytest "${DIR}/test_chendong_g4_embed_day.py" -q
"${ROOT}/.venv/bin/python" "${DIR}/chendong_n0_holdout_wording_compare.py"
"${ROOT}/.venv/bin/python" "${DIR}/chendong_n0_board_exam_5seed_from_probes.py" --optional
"${ROOT}/.venv/bin/python" "${DIR}/chendong_n0_board_exam_compare.py"
"${ROOT}/.venv/bin/python" "${DIR}/chendong_n0_board_train_exam_reconcile.py"
"${ROOT}/.venv/bin/python" "${ROOT}/scripts/neuro-g3g4g5-goal-gate.py" --write-latest > /dev/null
"${ROOT}/.venv/bin/python" "${DIR}/chendong_n0_g3_evidence_rollup.py"
bash "${DIR}/chendong_g3_hash_seed0_checkpoint.sh" > /dev/null
