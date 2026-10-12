import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chendong_g3_evidence_tag import resolve_g3_evidence_tag


def test_embed_day_script_prints_acc_summary():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_g4_embed_day.sh"
    r = subprocess.run(["bash", str(sh)], cwd=root, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    assert "g4_embed_acc_day" in r.stdout
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("{") and "g4_embed_acc_day" in ln][-1]
    payload = json.loads(line)
    assert payload["official_gate"] is False
    assert payload["g4_embed_acc_day"]["ewc"]["acc_only"] is True
    tag = resolve_g3_evidence_tag(root)
    on_disk = json.loads(
        (root / f"chendong/data/outbox/n0-embed-acc-{tag}-ewc.json").read_text(encoding="utf-8")
    )
    assert payload["g4_embed_acc_day"]["ewc"]["exam_second"] == on_disk.get("exam_second")


def test_g4_embed_and_day_shells_use_g3_evidence_tag():
    root = Path(__file__).resolve().parents[2]
    for name in ("chendong_g4_embed_day.sh", "chendong_g4_day.sh"):
        text = (root / "chendong/scripts" / name).read_text(encoding="utf-8")
        assert "chendong_g3_evidence_tag.py" in text
        assert "date +%Y%m%d" not in text
    teach = (root / "chendong/scripts/chendong_n0_embed_persistent_teach.py").read_text(
        encoding="utf-8"
    )
    assert "resolve_g3_evidence_tag" in teach
    assert 'strftime("%Y%m%d")' not in teach


def test_g4_day_script_prints_chain_summary():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_g4_day.sh"
    r = subprocess.run(["bash", str(sh)], cwd=root, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-800:]
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("{") and "g4_day_chain" in ln][-1]
    payload = json.loads(line)
    assert payload["official_gate"] is False
    assert payload["g4_day_chain"]["embed_acc"]["ewc"]["acc_only"] is True
    assert payload["g4_day_chain"]["l0_l1_oldbed"]["L0_seed0"]["exam_first"] is not None
    pj = payload["g4_day_chain"].get("pack_jia") or {}
    if pj:
        assert pj.get("b_beats_a_on_retest") is False
    pyi = payload["g4_day_chain"].get("pack_yi") or {}
    if pyi:
        assert pyi.get("ann_exam_second") is not None
    k1 = payload["g4_day_chain"].get("k1_oldbed") or {}
    if k1.get("k1_pass"):
        assert k1.get("official_gate") is False
    e5 = payload["g4_day_chain"].get("embed_ewc_5seed") or {}
    if e5.get("exam_second_mean") is not None:
        assert e5.get("official_gate") is False
