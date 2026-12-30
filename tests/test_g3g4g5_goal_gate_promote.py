"""§3 门禁 promote：未绿不得改 milestones；绿了只改 headline/focus。

issue #11（干净 clone 测试）：live 盘那几条断言读的是**不入库的本地私有数据**
（.gitignore 的 data/、chendong/data/*、vcompany 的 milestones）。干净 clone 没这些文件 ⇒
用 pytest.skip 并写明依赖哪份私有数据；带 tmp_path 夹具的单测照常在干净 clone 跑。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "neuro_g3g4g5_goal_gate", ROOT / "scripts" / "neuro-g3g4g5-goal-gate.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


# 本地私有数据（.gitignore 不入库）——live 盘断言缺它们时 skip，不算失败。
_NEED_G3_LOCAL = (
    ROOT / "chendong" / "data" / "growth-metrics.json",
    ROOT / "chendong" / "data" / "learning-episodes.jsonl",
    ROOT / "chendong" / "scripts" / "chendong_l0_grade.py",
    ROOT / "chendong" / "docs" / "交付声明_本交付不含神经基底_V0.md",
)
_NEED_G4_LOCAL = (
    ROOT / "docs" / "phase4_poc_evidence" / "fpga_o5_upd_zero_sim.json",
    ROOT / "data" / "phase8" / "stdp_sim_metrics.json",
    ROOT / "data" / "phase8" / "stdp_o34_coincidence_hard.json",
)


def _need_local(paths, label):
    """缺私有数据 ⇒ skip（写明哪份 + 替代路径），干净 clone 不判红（issue #11）。"""
    missing = [str(Path(p)) for p in paths if not Path(p).is_file()]
    if missing:
        pytest.skip(
            f"{label} 依赖本地私有数据（不入库，干净 clone 没有）: {', '.join(missing)} —— "
            "issue #11：标为需私有数据并 skip；替代：用 tmp_path 夹具的单测，CI 用 "
            "qa-neuro-baseline-run.py --tier ci（安装 verilator/yosys，见 README）"
        )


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
    _need_local(_NEED_G4_LOCAL, "G4 真盘")
    g4 = mod.check_g4()
    assert g4["ok"] is True
    assert g4["o5"] == "PASS"
    assert g4["k1_pass"] is True
    assert g4["current_object"] == "N0"
    assert g4["n0"]["has_neural_substrate"] is False
    assert g4["n0"]["object"] == "N0"


def test_live_disk_already_green_promote_is_noop():
    """生产已绿：再 promote 不得改 focus/headline。

    路径经 mod.MILESTONES（NEURO_MILESTONES / VCOMPANY_ROOT 可配，不再硬编码 /home/cx/vcompany）。
    """
    dest = Path(mod.MILESTONES)
    _need_local(
        (dest, *_NEED_G3_LOCAL, *_NEED_G4_LOCAL,
         ROOT / "runs" / "vendor-sim" / "e3_lava_smoke.json",
         ROOT / "runs" / "advantage-ladder" / "scene_unmeasured.json"),
        "live 门禁",
    )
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


def test_no_backfill_day_level_monotonic(tmp_path):
    """底线「不倒填活跃日历」：日级有序 -> ok。同日内秒级逆序不算倒填。"""
    p = tmp_path / "learning-episodes.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps({"ts": "2026-09-27T23:59:59+08:00"}),
                json.dumps({"ts": "2026-09-28T00:05:05+08:00"}),
                json.dumps({"ts": "2026-09-28T00:05:02+08:00"}),  # 同日秒级逆序：容忍
                json.dumps({"ts": "2026-09-29T08:00:00+08:00"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    nb = mod._episodes_no_backfill(p)
    assert nb["ok"] is True
    assert nb["first_day"] == "2026-09-27"
    assert nb["last_day"] == "2026-09-29"
    assert nb["backward_at"] is None


def test_no_backfill_detects_backfilled_old_day(tmp_path):
    """倒填：在 09-29 之后补一条 09-20 的旧日 -> 判红并给出定位。"""
    p = tmp_path / "learning-episodes.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps({"ts": "2026-09-28T10:00:00+08:00"}),
                json.dumps({"ts": "2026-09-29T10:00:00+08:00"}),
                json.dumps({"ts": "2026-09-20T10:00:00+08:00"}),  # 倒填
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    nb = mod._episodes_no_backfill(p)
    assert nb["ok"] is False
    assert nb["backward_at"]["day"] == "2026-09-20"
    assert nb["backward_at"]["after_max_day"] == "2026-09-29"
    assert nb["backward_at"]["line"] == 3


def test_no_backfill_tolerates_bad_lines_and_missing_file(tmp_path):
    """坏行/空行跳过；缺文件不炸（视为无证据）。"""
    p = tmp_path / "learning-episodes.jsonl"
    p.write_text('{"ts": "2026-09-28T10:00:00+08:00"}\nnot-json\n\n{"no_ts": 1}\n', encoding="utf-8")
    nb = mod._episodes_no_backfill(p)
    assert nb["ok"] is True
    assert nb["first_day"] == "2026-09-28"
    missing = mod._episodes_no_backfill(tmp_path / "nope.jsonl")
    assert missing["ok"] is True and missing["empty"] is True


def test_live_gate_g3_enforces_no_backfill_and_is_green():
    """真盘：G3 已把不倒填折进 ok，且当前为绿。"""
    _need_local(_NEED_G3_LOCAL, "G3 真盘")
    g3 = mod.check_g3()
    assert g3["no_backfill"] is True
    assert g3["no_backfill_detail"]["ok"] is True
    assert g3["ok"] is True


def test_g4_k1_baseline_surfaced_not_changed():
    """透明字段 additive：把「对哪个基线过」显式化；ok 判据不得变。"""
    _need_local(_NEED_G4_LOCAL, "G4 真盘")
    g4 = mod.check_g4()
    assert g4["ok"] is True
    assert g4["k1_pass"] is True
    assert g4["k1_baseline_used"] == "nearest_centroid"
    # 强基线必须与弱基线一起露面，读者不至于只看到 0.25625
    assert g4["baseline_time_binned_acc"] is not None
    assert g4["readout_min_usable_acc"] is not None
    assert g4["baseline_time_binned_acc"] >= g4["baseline_occ"]
    assert "time_binned" in (g4["k1_baseline_caveat"] or "")
