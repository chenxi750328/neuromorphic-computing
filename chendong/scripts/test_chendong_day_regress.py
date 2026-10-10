"""守口：chendong_day_regress.sh 必须在校 rollup 前刷新 §3 官方门禁盘证。"""
from pathlib import Path


def test_day_regress_writes_section3_gate_before_rollup():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_day_regress.sh"
    text = sh.read_text(encoding="utf-8")
    assert "neuro-g3g4g5-goal-gate.py" in text
    assert "--write-latest" in text
    gate_pos = text.index("neuro-g3g4g5-goal-gate.py")
    rollup_pos = text.index("chendong_n0_g3_evidence_rollup.py")
    checkpoint_pos = text.index("chendong_g3_hash_seed0_checkpoint.sh")
    assert gate_pos < rollup_pos < checkpoint_pos


def test_g3_hash_checkpoint_script_exists():
    root = Path(__file__).resolve().parents[2]
    assert (root / "chendong/scripts/chendong_g3_hash_seed0_checkpoint.sh").is_file()


def test_g3_board_refresh_uses_evidence_tag_not_calendar():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_g3_board_refresh.sh"
    text = sh.read_text(encoding="utf-8")
    assert "chendong_g3_evidence_tag.py" in text
    assert "date +%Y%m%d" not in text


def test_g3_board_refresh_refreshes_checkpoint_latest():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_g3_board_refresh.sh"
    text = sh.read_text(encoding="utf-8")
    assert "chendong_g3_hash_seed0_checkpoint.sh" in text
    assert "chendong_n0_g3_evidence_rollup.py" not in text
