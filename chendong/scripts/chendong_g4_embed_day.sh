#!/usr/bin/env bash
# G4 字向量旁路：只读考试 + 相关单测（不训练整网 N0、不烧 PL）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${ROOT}/.venv/bin/python"
DIR="${ROOT}/chendong/scripts"
BODY="${ROOT}/chendong/data/body"
cd "${DIR}"
"${PY}" -m pytest \
  test_chendong_n0_embed_persistent_teach.py::test_acc_only_does_not_change_digest \
  test_chendong_n0_embed_persistent_teach.py::test_embed_acc_dest_follows_evidence_tag_not_calendar \
  -q
"${PY}" chendong_n0_embed_persistent_teach.py --acc-only --acc-label naive \
  --ckpt "${BODY}/n0-embed-persistent.pt" >/dev/null
"${PY}" chendong_n0_embed_persistent_teach.py --acc-only --acc-label ewc \
  --ckpt "${BODY}/n0-embed-ewc-persistent.pt" >/dev/null
TAG="$("${PY}" "${DIR}/chendong_g3_evidence_tag.py")"
"${PY}" - <<PY
import json
from pathlib import Path
root = Path("${ROOT}")
ob = root / "chendong/data/outbox"
out = {}
for label in ("naive", "ewc"):
    p = ob / f"n0-embed-acc-${TAG}-{label}.json"
    if p.is_file():
        b = json.loads(p.read_text(encoding="utf-8"))
        out[label] = {
            "exam_first": b.get("exam_first"),
            "exam_second": b.get("exam_second"),
            "retest_first": b.get("retest_first"),
            "acc_only": b.get("acc_only"),
            "weight_changed_this_process": b.get("weight_changed_this_process"),
        }
print(json.dumps({"g4_embed_acc_day": out, "official_gate": False}, ensure_ascii=False))
PY
echo "G4 embed acc-only ok (naive + ewc outbox refreshed)"
