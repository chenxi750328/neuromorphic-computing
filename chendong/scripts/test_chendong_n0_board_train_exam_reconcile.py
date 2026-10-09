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
    assert "hash_seed0_train_vs_board" in p


def test_hash_seed0_train_vs_board_side_by_side(tmp_path: Path):
    import json

    root = tmp_path
    ob = root / "chendong/data/outbox"
    ob.mkdir(parents=True)
    tag = "20261009"
    (ob / f"n0-answer-persistent-{tag}-seed0-e80-spell-hash.json").write_text(
        json.dumps({"knobs": {"seed": 0}, "exam_second": 0.8, "FAST-LIVE": False}),
        encoding="utf-8",
    )
    (ob / f"n0-board-exam-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell-hash.json").write_text(
        json.dumps(
            {
                "exam_hits": 14,
                "exam_split": {"second10_hits": 8},
                "load_meta": {"phase2_hydrated_from_phase1_ckpt": True},
            }
        ),
        encoding="utf-8",
    )
    row = build_payload(tag, root)["hash_seed0_train_vs_board"]
    assert row["train_exam_second"] == 0.8
    assert row["board_exam_hits"] == 14
    assert row["board_exam_split"]["second10_hits"] == 8


def test_char_seed0_train_vs_board_side_by_side(tmp_path: Path):
    import json

    root = tmp_path
    ob = root / "chendong/data/outbox"
    ob.mkdir(parents=True)
    tag = "20261009"
    (ob / f"n0-answer-persistent-{tag}-seed0-e80-spell.json").write_text(
        json.dumps({"knobs": {"seed": 0}, "exam_second": 0.6, "FAST-LIVE": False}),
        encoding="utf-8",
    )
    (ob / f"n0-board-exam-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell.json").write_text(
        json.dumps({"exam_hits": 10, "exam_split": {"second10_hits": 3}}),
        encoding="utf-8",
    )
    row = build_payload(tag, root)["char_seed0_train_vs_board"]
    assert row["train_exam_second"] == 0.6
    assert row["board_exam_hits"] == 10
