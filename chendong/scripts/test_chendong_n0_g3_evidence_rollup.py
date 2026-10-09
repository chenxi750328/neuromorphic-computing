import json
from pathlib import Path

from chendong_n0_g3_evidence_rollup import _extract_seeds, _load


def test_load_missing_returns_none(tmp_path: Path):
    assert _load(tmp_path / "missing.json") is None


def test_extract_seeds_from_single_blob():
    rows = _extract_seeds({
        "exam_first": 1.0,
        "exam_second": 0.6,
        "retest_first": 0.7,
        "FAST-LIVE": False,
        "knobs": {"seed": 0},
    })
    assert len(rows) == 1 and rows[0]["seed"] == 0


def test_load_roundtrip(tmp_path: Path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert _load(p) == {"ok": True}
