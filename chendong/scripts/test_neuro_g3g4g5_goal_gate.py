#!/usr/bin/env python3
"""守卫全景 §3 门禁 `scripts/neuro-g3g4g5-goal-gate.py` 的两条红线。

背景（质量活动 §2.2）：该文件名含连字符，不能常规 import，此前**零直接单测**。
它的 `ok` 就是 G3/G4/G5 机侧完成门。若下面两条被重构静默改坏，门禁绿会失真：

1. `_episodes_no_backfill`：日级倒填必须判失败；同日内秒级逆序不算倒填。
2. `promote_milestones`：整门未绿、文件不存在、或 headline 已是绿态，都**不得改**里程碑。

只用临时文件。不读、不写真实 `learning-episodes.jsonl` 与 `neuromorphic-milestones.json`。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_GATE = Path(__file__).resolve().parents[2] / "scripts" / "neuro-g3g4g5-goal-gate.py"
_spec = importlib.util.spec_from_file_location("neuro_g3g4g5_goal_gate", _GATE)
assert _spec is not None and _spec.loader is not None
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def _write_episodes(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_missing_episode_file_is_empty_ok(tmp_path: Path):
    out = gate._episodes_no_backfill(tmp_path / "missing.jsonl")
    assert out["ok"] is True
    assert out["empty"] is True
    assert out["backward_at"] is None
    assert out["first_day"] is None


def test_blank_and_bad_json_do_not_count_as_days(tmp_path: Path):
    path = tmp_path / "ep.jsonl"
    _write_episodes(path, ["", "not-json", '{"ts": "short"}', '{"no_ts": 1}'])
    out = gate._episodes_no_backfill(path)
    assert out["ok"] is True
    assert out["empty"] is False
    assert out["first_day"] is None
    assert out["last_day"] is None
    assert out["backward_at"] is None


def test_monotonic_days_pass(tmp_path: Path):
    path = tmp_path / "ep.jsonl"
    _write_episodes(
        path,
        [
            '{"ts": "2026-10-06T23:00:00"}',
            '{"ts": "2026-10-07T01:00:00"}',
            '{"ts": "2026-10-08T00:01:00"}',
        ],
    )
    out = gate._episodes_no_backfill(path)
    assert out["ok"] is True
    assert out["first_day"] == "2026-10-06"
    assert out["last_day"] == "2026-10-08"
    assert out["backward_at"] is None


def test_same_day_reverse_clock_is_not_backfill(tmp_path: Path):
    path = tmp_path / "ep.jsonl"
    _write_episodes(
        path,
        [
            '{"ts": "2026-10-08T15:00:00"}',
            '{"ts": "2026-10-08T00:01:00"}',
        ],
    )
    out = gate._episodes_no_backfill(path)
    assert out["ok"] is True
    assert out["backward_at"] is None


def test_earlier_calendar_day_after_a_later_day_fails(tmp_path: Path):
    path = tmp_path / "ep.jsonl"
    _write_episodes(
        path,
        [
            '{"ts": "2026-10-06T12:00:00"}',
            '{"ts": "2026-10-08T12:00:00"}',
            '{"ts": "2026-10-07T12:00:00"}',
            '{"ts": "2026-10-05T12:00:00"}',
        ],
    )
    out = gate._episodes_no_backfill(path)
    assert out["ok"] is False
    assert out["backward_at"]["day"] == "2026-10-07"
    assert out["backward_at"]["after_max_day"] == "2026-10-08"
    assert out["backward_at"]["line"] == 3
    assert out["last_day"] == "2026-10-05"


def test_promote_refuses_when_gate_not_ok(tmp_path: Path):
    dest = tmp_path / "milestones.json"
    original = '{"headline": "old", "focus": ["keep"]}\n'
    dest.write_text(original, encoding="utf-8")
    out = gate.promote_milestones({"ok": False, "g3": {"active_day_count": 1}}, dest)
    assert out == {"promoted": False, "reason": "gate_not_ok"}
    assert dest.read_text(encoding="utf-8") == original


def test_promote_refuses_when_milestones_missing(tmp_path: Path):
    dest = tmp_path / "missing.json"
    out = gate.promote_milestones({"ok": True, "g3": {"active_day_count": 7}}, dest)
    assert out == {"promoted": False, "reason": "no_milestones"}
    assert not dest.exists()


def test_promote_refuses_when_already_green(tmp_path: Path):
    dest = tmp_path / "milestones.json"
    original = json.dumps({"headline": gate.GREEN_HEADLINE, "focus": ["human"]}, ensure_ascii=False)
    dest.write_text(original, encoding="utf-8")
    out = gate.promote_milestones({"ok": True, "g3": {"active_day_count": 27}}, dest)
    assert out["promoted"] is False
    assert out["reason"] == "already_promoted"
    assert dest.read_text(encoding="utf-8") == original


def test_promote_writes_headline_only_when_ok(tmp_path: Path):
    dest = tmp_path / "milestones.json"
    dest.write_text(
        json.dumps(
            {
                "headline": "old",
                "focus": ["old"],
                "chen_dong": {"evolution": [{"id": "SYS-M2", "progress": "old"}, {"id": "OTHER", "progress": "stay"}]},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out = gate.promote_milestones({"ok": True, "g3": {"active_day_count": 27}}, dest)
    assert out["promoted"] is True
    assert out["days"] == 27
    ms = json.loads(dest.read_text(encoding="utf-8"))
    assert ms["headline"] == gate.GREEN_HEADLINE
    assert ms["focus"] == list(gate.GREEN_FOCUS)
    evo = {item["id"]: item["progress"] for item in ms["chen_dong"]["evolution"]}
    assert "active_days=27" in evo["SYS-M2"]
    assert evo["OTHER"] == "stay"
