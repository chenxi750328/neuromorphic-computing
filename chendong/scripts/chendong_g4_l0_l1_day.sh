#!/usr/bin/env bash
# G4 旧床 L0/L1 旁路：刷新 outbox + 单测（不烧 PL、不翻基底）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${ROOT}/.venv/bin/python"
cd "${ROOT}/chendong/scripts"
"${PY}" -m pytest test_chendong_l0_l1_probe.py -q
"${PY}" chendong_l0_l1_probe.py >/dev/null
echo "G4 L0/L1 oldbed probe ok"
