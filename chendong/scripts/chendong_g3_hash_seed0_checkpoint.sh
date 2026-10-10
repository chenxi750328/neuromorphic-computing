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
  EVID_TAG="$("${PY}" "${DIR}/chendong_g3_evidence_tag.py")"
  for s in 0 1 2 3 4; do
    "${PY}" "${DIR}/chendong_n0_hash_seed0_phase2_verify.py" --seed "$s" --tag "$EVID_TAG"
    "${PY}" "${DIR}/chendong_n0_char_seed0_phase2_verify.py" --seed "$s" --tag "$EVID_TAG"
  done
fi
"${PY}" "${DIR}/chendong_n0_g3_evidence_rollup.py"
TAG="$("${PY}" "${DIR}/chendong_g3_evidence_tag.py")"
"${PY}" - <<PY
import json
from pathlib import Path
root = Path("${ROOT}")
rollup = json.loads(
    (root / "chendong/data/outbox/n0-g3-evidence-rollup-${TAG}.json").read_text(encoding="utf-8")
)
g = rollup.get("g3_goal_hash_seed0_breakpoint") or {}
gc = rollup.get("g3_goal_char_seed0_breakpoint") or {}
matrix = rollup.get("g3_train_vs_board_all_seeds") or {}
h5 = rollup.get("g3_board_exam20_hash_5seed") or {}
c5 = rollup.get("g3_board_exam20_char_5seed") or {}
cmp_xp = rollup.get("g3_board_exam20_xp_compare") or {}


def _seed0_hits(arm: str):
    for row in matrix.get(arm) or []:
        if row.get("seed") == 0:
            return row.get("board_exam_hits"), row.get("train_exam_second")
    return None, None


hh, ht = _seed0_hits("hash")
ch, ct = _seed0_hits("char")
payload = {
    "schema": "n0-g3-checkpoint-latest",
    "official_gate": False,
    "goal_hash_seed0_breakpoint_ok": g.get("goal_breakpoint_ok"),
    "g3_goal_hash_seed0_breakpoint": g,
    "goal_char_seed0_breakpoint_ok": gc.get("goal_breakpoint_ok"),
    "g3_goal_char_seed0_breakpoint": gc or None,
    "xprocess_breakpoints_all_confirmed": rollup.get("g3_xprocess_breakpoints_all_confirmed"),
    "train_path": g.get("train_path"),
    "g3_board_exam_seed0": {
        "hash_board_hits": hh,
        "hash_train_exam_second": ht,
        "char_board_hits": ch,
        "char_train_exam_second": ct,
        "note": "推进面 20 考句 vs 训练三数分报，非 FAST-LIVE",
    },
    "g3_board_exam20_seed0_headline": rollup.get("g3_board_exam20_seed0_headline"),
    "g3_train_vs_board_all_seeds": rollup.get("g3_train_vs_board_all_seeds"),
    "g3_hash_5seed_mean_exam": h5.get("mean_exam_exact"),
    "g3_char_5seed_mean_exam": c5.get("mean_exam_exact"),
    "g3_hash_5seed_from_probes": h5.get("aggregated_from_per_seed_probes"),
    "g3_char_5seed_from_probes": c5.get("aggregated_from_per_seed_probes"),
    "g3_board_exam20_xp_compare_headline": (
        {
            "official_gate": False,
            "note": "seed0 双臂 20 考句逐题对照；≠ 训练三数/FAST-LIVE。",
            "n_char_only": cmp_xp.get("n_char_only"),
            "n_hash_only": cmp_xp.get("n_hash_only"),
            "char_exam_exact": cmp_xp.get("char_exam_exact"),
            "hash_exam_exact": cmp_xp.get("hash_exam_exact"),
        }
        if cmp_xp
        else None
    ),
    "spell_train_all_fast_live_false": (
        (rollup.get("hash_cross_process") or {}).get("all_fast_live_false") is True
        and (rollup.get("char_cross_process") or {}).get("all_fast_live_false") is True
    ),
    "g4_day_headline": rollup.get("g4_day_headline"),
    "g4_n0_gate_official": rollup.get("g4_n0_gate_headline"),
    "g4_k1_oldbed": rollup.get("g4_k1_oldbed_headline"),
    "g4_embed_ewc_5seed": rollup.get("g4_embed_ewc_5seed_headline"),
    "g3_holdout_third_wording": rollup.get("g3_holdout_third_wording_headline"),
    "g3_phase2_surprise": rollup.get("g3_phase2_surprise_headline"),
    "g3_hash_seed0_phase2_verify": rollup.get("g3_hash_seed0_phase2_verify"),
    "g3_char_seed0_phase2_verify": rollup.get("g3_char_seed0_phase2_verify"),
    "g3_spell_per_seed_outbox": rollup.get("g3_spell_per_seed_outbox"),
    "g3_hash_spell_phase2_verify_5seed": rollup.get("g3_hash_spell_phase2_verify_5seed"),
    "g3_char_spell_phase2_verify_5seed": rollup.get("g3_char_spell_phase2_verify_5seed"),
    "g3_growth_metrics_headline": rollup.get("g3_growth_metrics_headline"),
    "g3_section3_goal_gate_official": rollup.get("g3_section3_goal_gate_headline"),
    "g3_exam_facts_20_headline": rollup.get("g3_exam_facts_20_headline"),
    "rollup_meta": {
        "day": rollup.get("day"),
        "sources_n": len(rollup.get("sources") or {}),
        "rollup_relpath": f"chendong/data/outbox/n0-g3-evidence-rollup-${TAG}.json",
        "checkpoint_relpath": "chendong/data/outbox/n0-g3-checkpoint-latest.json",
        "official_gate": False,
        "note": "推进面一页证据索引；不含 FAST-LIVE 过门声明",
    },
}
dest = root / "chendong/data/outbox/n0-g3-checkpoint-latest.json"
dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False))
print(json.dumps({"out": str(dest.relative_to(root))}, ensure_ascii=False))
PY
