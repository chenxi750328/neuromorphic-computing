import subprocess
from pathlib import Path


def test_checkpoint_script_fast_path_exits_zero():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_g3_hash_seed0_checkpoint.sh"
    r = subprocess.run(["bash", str(sh)], cwd=root, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert "confirmed" in r.stdout
    assert "sources" in r.stdout
