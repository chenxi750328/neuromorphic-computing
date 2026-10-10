#!/usr/bin/env bash
# 刷新看板 20 考句五种子旁路（慢，不纳入默认 day_regress）。不训练。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${ROOT}/.venv/bin/python"
DIR="${ROOT}/chendong/scripts"
TAG="$("${PY}" "${DIR}/chendong_g3_evidence_tag.py")"
"${PY}" "${DIR}/chendong_n0_board_exam_probe.py" \
  --ckpt "chendong/data/body/n0-answer-persistent-${TAG}-seed0-e80-spell-hash.pt" --seed 0 --tag "${TAG}"
"${PY}" "${DIR}/chendong_n0_board_exam_probe.py" \
  --ckpt "chendong/data/body/n0-answer-persistent-${TAG}-seed0-e80-spell.pt" --seed 0 --tag "${TAG}"
for s in 1 2 3 4; do
  "${PY}" "${DIR}/chendong_n0_board_exam_probe.py" \
    --ckpt "n0-answer-persistent-${TAG}-seed${s}-e80-spell-hash.pt" --seed "${s}" --tag "${TAG}"
  "${PY}" "${DIR}/chendong_n0_board_exam_probe.py" \
    --ckpt "n0-answer-persistent-${TAG}-seed${s}-e80-spell.pt" --seed "${s}" --tag "${TAG}"
done
"${PY}" "${DIR}/chendong_n0_board_exam_5seed_from_probes.py" --tag "${TAG}"
"${PY}" "${DIR}/chendong_n0_board_exam_compare.py"
"${PY}" "${DIR}/chendong_n0_board_train_exam_reconcile.py"
echo "Note: hash seed0 ckpt with phase_done=1 triggers ~2.5min phase2 hydration on first board ask in-process."
bash "${DIR}/chendong_g3_hash_seed0_checkpoint.sh" > /dev/null
echo "G3 board exam 5seed + compare + rollup + n0-g3-checkpoint-latest refreshed"
