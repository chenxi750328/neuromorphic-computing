import json
from pathlib import Path

from chendong_n0_g3_evidence_rollup import _load


def test_load_missing_returns_none(tmp_path: Path):
    assert _load(tmp_path / "missing.json") is None


def test_load_roundtrip(tmp_path: Path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert _load(p) == {"ok": True}
