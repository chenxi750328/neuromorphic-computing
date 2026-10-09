import subprocess
from pathlib import Path


def test_checkpoint_script_fast_path_exits_zero():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_g3_hash_seed0_checkpoint.sh"
    r = subprocess.run(["bash", str(sh)], cwd=root, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert "confirmed" in r.stdout
    assert "sources" in r.stdout
    assert "n0-char-seed0-breakpoint" in r.stdout
    assert "goal_hash_seed0_breakpoint_ok" in r.stdout
    assert "g3_board_exam_seed0" in r.stdout
    assert "g3_hash_5seed_mean_exam" in r.stdout
    assert "g4_n0_gate_official" in r.stdout


def test_xprocess_checkpoint_alias_exits_zero():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_g3_xprocess_checkpoint.sh"
    r = subprocess.run(["bash", str(sh)], cwd=root, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert "n0-hash-seed34-breakpoint" in r.stdout
