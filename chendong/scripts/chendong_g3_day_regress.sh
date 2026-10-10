#!/usr/bin/env bash
# 当日 G3 推进面探针/rollup 单测束（不跑训练、不上板）。
# 守口入口：只跑本脚本列出的 pytest；勿对 chendong/scripts 整目录 pytest（会混入无关用例）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${ROOT}/.venv/bin/python"
cd "${ROOT}/chendong/scripts"
exec "${PY}" -m pytest \
  test_chendong_n0_g3_evidence_rollup.py \
  test_chendong_g3_evidence_tag.py \
  test_chendong_g3_no_calendar_tag_defaults.py \
  test_chendong_n0_g3_evidence_rollup_helpers.py \
  test_chendong_n0_holdout_wording_probe.py \
  test_chendong_n0_holdout_wording_compare.py \
  test_chendong_n0_phase2_surprise_probe.py \
  test_chendong_n0_answer_train.py \
  test_chendong_n0_board_sheet_probe.py \
  test_chendong_n0_board_exam_probe.py \
  test_chendong_n0_board_ask_hydrate.py \
  test_chendong_n0_board_exam_compare.py \
  test_chendong_n0_board_exam_hash5seed.py \
  test_chendong_n0_board_exam_char5seed.py \
  test_chendong_n0_board_exam_5seed_from_probes.py \
  test_chendong_n0_board_train_exam_reconcile.py \
  test_chendong_n0_hash_seed0_breakpoint_confirm.py \
  test_chendong_n0_hash_seed12_breakpoint_confirm.py \
  test_chendong_n0_hash_seed_group_breakpoint_confirm.py \
  test_chendong_n0_char_seed0_breakpoint_confirm.py \
  test_chendong_n0_char_seed_group_breakpoint_confirm.py \
  test_chendong_exam_facts.py \
  test_chendong_n0_answer_persistent_spell.py \
  test_chendong_n0_hash_seed0_phase2_verify.py \
  test_chendong_n0_char_seed0_phase2_verify.py \
  test_chendong_n0_full_arch_diag.py \
  test_chendong_g3_hash_seed0_checkpoint.py \
  test_chendong_day_regress.py \
  -q "$@"
