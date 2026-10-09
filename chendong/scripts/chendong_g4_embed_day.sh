#!/usr/bin/env bash
# G4 字向量旁路：只读考试 + 相关单测（不训练整网 N0、不烧 PL）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${ROOT}/.venv/bin/python"
BODY="${ROOT}/chendong/data/body"
cd "${ROOT}/chendong/scripts"
"${PY}" -m pytest test_chendong_n0_embed_persistent_teach.py::test_acc_only_does_not_change_digest -q
"${PY}" chendong_n0_embed_persistent_teach.py --acc-only --acc-label naive \
  --ckpt "${BODY}/n0-embed-persistent.pt" >/dev/null
"${PY}" chendong_n0_embed_persistent_teach.py --acc-only --acc-label ewc \
  --ckpt "${BODY}/n0-embed-ewc-persistent.pt" >/dev/null
echo "G4 embed acc-only ok (naive + ewc outbox refreshed)"
