#!/usr/bin/env bash
# G4 旧床 L0/L1 旁路：刷新 outbox + 单测（不烧 PL、不翻基底）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${ROOT}/.venv/bin/python"
cd "${ROOT}/chendong/scripts"
"${PY}" -m pytest test_chendong_l0_l1_probe.py -q
"${PY}" chendong_l0_l1_probe.py >/dev/null
"${PY}" - <<PY
import json
from pathlib import Path
root = Path("${ROOT}")
p = root / "chendong/data/outbox/l0-l1-probe-latest.json"
if p.is_file():
    b = json.loads(p.read_text(encoding="utf-8"))
    l0 = (b.get("arms") or {}).get("L0", [{}])[0]
    l1 = (b.get("arms") or {}).get("L1", [{}])[0]
    print(
        json.dumps(
            {
                "g4_l0_l1_oldbed": {"L0_seed0": l0, "L1_seed0": l1},
                "official_gate": False,
                "has_neural_substrate": b.get("has_neural_substrate"),
            },
            ensure_ascii=False,
        )
    )
PY
echo "G4 L0/L1 oldbed probe ok"
