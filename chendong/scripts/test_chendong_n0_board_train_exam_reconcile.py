from pathlib import Path

from chendong_n0_board_train_exam_reconcile import build_payload, _train_seeds


def test_train_seeds_from_combined(tmp_path: Path):
    ob = tmp_path
    blob = {
        "seeds": [{"seed": 1, "exam_first": 1.0, "exam_second": 0.5, "retest_first": 0.6, "FAST-LIVE": False}],
    }
    (ob / "n0-answer-persistent-20261009-seed12-e80-spell-hash.json").write_text(
        __import__("json").dumps(blob), encoding="utf-8"
    )
    rows = _train_seeds("20261009", ob, "hash")
    assert rows[0]["seed"] == 1


def test_build_payload_minimal(tmp_path: Path, monkeypatch):
    root = tmp_path
    (root / "chendong/data/outbox").mkdir(parents=True)
    monkeypatch.chdir(root)
    p = build_payload("20261009", root)
    assert p["schema"].endswith("-v0")
    assert "note" in p
