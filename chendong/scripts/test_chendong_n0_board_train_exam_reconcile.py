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


def test_hash_seed12_train_vs_board_side_by_side(tmp_path: Path):
    import json

    root = tmp_path
    ob = root / "chendong/data/outbox"
    ob.mkdir(parents=True)
    tag = "20261009"
    (ob / f"n0-answer-persistent-{tag}-seed12-e80-spell-hash.json").write_text(
        json.dumps(
            {
                "seeds": [
                    {"seed": 1, "exam_second": 0.6, "retest_first": 0.5, "FAST-LIVE": False},
                    {"seed": 2, "exam_second": 0.6, "retest_first": 0.6, "FAST-LIVE": False},
                ]
            }
        ),
        encoding="utf-8",
    )
    for s, hits in ((1, 11), (2, 12)):
        slug = f"n0-answer-persistent-{tag}-seed{s}-e80-spell-hash"
        (ob / f"n0-board-exam-probe-{tag}-{slug}.json").write_text(
            json.dumps({"exam_hits": hits, "exam_exact": hits / 20, "exam_split": {"second10_hits": 1}}),
            encoding="utf-8",
        )
    rows = build_payload(tag, root)["hash_seed12_train_vs_board"]
    assert len(rows) == 2
    assert rows[0]["train_exam_second"] == 0.6
    assert rows[0]["board_exam_hits"] == 11
    assert rows[1]["board_exam_hits"] == 12


def test_hash_seed34_train_vs_board_side_by_side(tmp_path: Path):
    import json

    root = tmp_path
    ob = root / "chendong/data/outbox"
    ob.mkdir(parents=True)
    tag = "20261009"
    (ob / f"n0-answer-persistent-{tag}-seed34-e80-spell-hash.json").write_text(
        json.dumps(
            {
                "seeds": [
                    {"seed": 3, "exam_second": 0.7, "retest_first": 0.4, "FAST-LIVE": False},
                    {"seed": 4, "exam_second": 0.7, "retest_first": 0.6, "FAST-LIVE": False},
                ]
            }
        ),
        encoding="utf-8",
    )
    for s, hits in ((3, 9), (4, 10)):
        slug = f"n0-answer-persistent-{tag}-seed{s}-e80-spell-hash"
        (ob / f"n0-board-exam-probe-{tag}-{slug}.json").write_text(
            json.dumps({"exam_hits": hits, "exam_exact": hits / 20}),
            encoding="utf-8",
        )
    rows = build_payload(tag, root)["hash_seed34_train_vs_board"]
    assert rows[1]["board_exam_hits"] == 10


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
