#!/usr/bin/env bash
# G4 推进面日链：字向量只读 acc + 旧床 L0/L1 旁路（不烧 PL、不训整网 spell）。
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${ROOT}/.venv/bin/python"
bash "${DIR}/chendong_g4_embed_day.sh"
bash "${DIR}/chendong_g4_l0_l1_day.sh"
TAG="$("${PY}" "${DIR}/chendong_g3_evidence_tag.py")"
"${PY}" - <<PY
import json
from pathlib import Path
root = Path("${ROOT}")
ob = root / "chendong/data/outbox"
embed = {}
for label in ("naive", "ewc"):
    p = ob / f"n0-embed-acc-${TAG}-{label}.json"
    if p.is_file():
        b = json.loads(p.read_text(encoding="utf-8"))
        embed[label] = {
            "exam_first": b.get("exam_first"),
            "exam_second": b.get("exam_second"),
            "retest_first": b.get("retest_first"),
            "acc_only": b.get("acc_only"),
            "weight_changed_this_process": b.get("weight_changed_this_process"),
        }
l0_l1 = None
lp = ob / "l0-l1-probe-latest.json"
if lp.is_file():
    b = json.loads(lp.read_text(encoding="utf-8"))
    arms = b.get("arms") or {}
    l0_l1 = {
        "L0_seed0": (arms.get("L0") or [{}])[0],
        "L1_seed0": (arms.get("L1") or [{}])[0],
    }
gate = None
gp = ob / "g4-n0-gate-latest.json"
if gp.is_file():
    g = json.loads(gp.read_text(encoding="utf-8"))
    gate = {
        "ok": g.get("ok"),
        "exam_first_update": g.get("exam_first_update"),
        "exam_first_no_train": g.get("exam_first_no_train"),
        "retest_update": g.get("retest_update"),
        "retest_no_train": g.get("retest_no_train"),
        "note": "官方 G4 N0 门摘要；与 embed 只读分报",
    }
pack_jia = None
jp = ob / "pack-jia-latest.json"
if jp.is_file():
    j = json.loads(jp.read_text(encoding="utf-8"))
    pack_jia = {
        "b_beats_a_on_retest": j.get("b_beats_a_on_retest"),
        "note": "包甲推进面；不是 spell FAST-LIVE 门",
    }
pack_yi = None
yp = ob / "pack-yi-latest.json"
if yp.is_file():
    y = json.loads(yp.read_text(encoding="utf-8"))
    ann = y.get("ann") or {}
    pack_yi = {
        "ok": y.get("ok"),
        "ann_exam_second": ann.get("exam_second"),
        "note": "包乙 ANN 对照；旧床旁路",
    }
embed_ewc_5seed = None
ep = ob / "n0-embed-ewc-5seed.json"
if ep.is_file():
    e5 = json.loads(ep.read_text(encoding="utf-8"))
    sm = e5.get("summary") or {}
    embed_ewc_5seed = {
        "exam_second_mean": sm.get("exam_second_mean"),
        "retest_first_mean": sm.get("retest_first_mean"),
        "frozen_all": sm.get("frozen_all"),
        "official_gate": False,
        "note": "EWC 5seed 旁证；单种子 official embed 见 embed_acc.ewc",
    }
k1_oldbed = None
kp = ob / "g4-k1-seed-probe.json"
if kp.is_file():
    probe = json.loads(kp.read_text(encoding="utf-8"))
    runs = probe.get("runs") or []
    n_pass = sum(1 for r in runs if r.get("k1_pass"))
    k1_oldbed = {
        "k1_pass": f"{n_pass}/{len(runs)}" if runs else None,
        "official_gate": False,
        "note": "旧床 k1 旁证；与 N0 整网官方门分报",
    }
print(
    json.dumps(
        {
            "g4_day_chain": {
                "embed_acc": embed,
                "l0_l1_oldbed": l0_l1,
                "n0_gate": gate,
                "embed_ewc_5seed": embed_ewc_5seed,
                "k1_oldbed": k1_oldbed,
                "pack_jia": pack_jia,
                "pack_yi": pack_yi,
            },
            "official_gate": False,
        },
        ensure_ascii=False,
    )
)
PY
