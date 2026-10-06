"""§3 门禁 promote：未绿不得改 milestones；绿了只改 headline/focus。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "neuro_g3g4g5_goal_gate", ROOT / "scripts" / "neuro-g3g4g5-goal-gate.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_promote_is_noop_when_gate_not_ok(tmp_path):
    dest = tmp_path / "neuromorphic-milestones.json"
    dest.write_text(json.dumps({"headline": "OLD", "focus": ["keep"]}, ensure_ascii=False), encoding="utf-8")
    out = mod.promote_milestones({"ok": False, "g3": {"active_day_count": 6}}, dest)
    assert out["promoted"] is False
    ms = json.loads(dest.read_text(encoding="utf-8"))
    assert ms["headline"] == "OLD"
    assert ms["focus"] == ["keep"]


def test_promote_rewrites_headline_only_when_ok(tmp_path):
    dest = tmp_path / "neuromorphic-milestones.json"
    dest.write_text(
        json.dumps(
            {
                "headline": "OLD",
                "focus": ["G3：6/7"],
                "chen_dong": {"evolution": [{"id": "SYS-M2", "progress": "6/7"}]},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out = mod.promote_milestones({"ok": True, "g3": {"active_day_count": 7}}, dest)
    assert out["promoted"] is True
    ms = json.loads(dest.read_text(encoding="utf-8"))
    assert ms["headline"] == mod.GREEN_HEADLINE
    assert ms["focus"] == mod.GREEN_FOCUS
    assert "7" in ms["chen_dong"]["evolution"][0]["progress"]


def test_promote_does_not_clobber_focus_when_already_green(tmp_path):
    dest = tmp_path / "neuromorphic-milestones.json"
    dest.write_text(
        json.dumps(
            {"headline": mod.GREEN_HEADLINE, "focus": ["人侧：关单"]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out = mod.promote_milestones({"ok": True, "g3": {"active_day_count": 7}}, dest)
    assert out["promoted"] is False
    assert out["reason"] == "already_promoted"
    ms = json.loads(dest.read_text(encoding="utf-8"))
    assert ms["focus"] == ["人侧：关单"]


def test_g4_ok_stays_old_bed_n0_is_sidecar():
    """官方 g4.ok 仍是 O5+O34。N0 是当前对象 sidecar，过/不过都不冲旧床。"""
    g4 = mod.check_g4()
    assert g4["ok"] is True
    assert g4["o5"] == "PASS"
    assert g4["k1_pass"] is True
    assert g4["current_object"] == "N0"
    assert g4["n0"]["has_neural_substrate"] is False
    assert g4["n0"]["object"] == "N0"


def test_live_disk_already_green_promote_is_noop():
    """生产已绿：再 promote 不得改 focus/headline。"""
    dest = Path("/home/cx/vcompany/data/neuromorphic-milestones.json")
    before = dest.read_text(encoding="utf-8")
    report = mod.build_report()
    assert report["ok"] is True
    # 不硬编码活跃日数（会随日历腐化）；断言「反映磁盘 growth-metrics 且过门槛」
    growth = json.loads(
        (ROOT / "chendong" / "data" / "growth-metrics.json").read_text(encoding="utf-8")
    )
    assert report["g3"]["active_day_count"] == len(growth.get("active_days", []))
    assert report["g3"]["active_day_count"] >= 7
    out = mod.promote_milestones(report)
    assert out["promoted"] is False
    assert out["reason"] == "already_promoted"
    after = dest.read_text(encoding="utf-8")
    assert before == after


def test_g4_k1_baseline_surfaced_not_changed():
    """透明字段 additive：把「对哪个基线过」显式化；ok 判据不得变。"""
    g4 = mod.check_g4()
    assert g4["ok"] is True
    assert g4["k1_pass"] is True
    assert g4["k1_baseline_used"] == "nearest_centroid"
    # 强基线必须与弱基线一起露面，读者不至于只看到 0.25625
    assert g4["baseline_time_binned_acc"] is not None
    assert g4["readout_min_usable_acc"] is not None
    assert g4["baseline_time_binned_acc"] >= g4["baseline_occ"]
    assert "time_binned" in (g4["k1_baseline_caveat"] or "")
