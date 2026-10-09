from pathlib import Path

from chendong_n0_char_seed0_breakpoint_confirm import build_payload


def test_build_payload_confirmed(tmp_path: Path):
    root = tmp_path
    tag = "20261009"
    body = root / "chendong/data/body"
    ob = root / "chendong/data/outbox"
    body.mkdir(parents=True)
    ob.mkdir(parents=True)
    pt = body / f"n0-answer-persistent-{tag}-seed0-e80-spell.pt"
    pt.write_bytes(b"x")
    (ob / f"n0-answer-persistent-{tag}-seed0-e80-spell.json").write_text(
        __import__("json").dumps(
            {"exam_first": 1.0, "exam_second": 0.6, "retest_first": 0.7, "FAST-LIVE": False}
        ),
        encoding="utf-8",
    )
    p = build_payload(root, tag)
    assert p["confirmed"] is True
    assert p["legacy_outbox_no_phase1_ckpt"] is True


def test_build_payload_with_phase1_ckpt(tmp_path: Path):
    root = tmp_path
    tag = "20261009"
    body = root / "chendong/data/body"
    ob = root / "chendong/data/outbox"
    body.mkdir(parents=True)
    ob.mkdir(parents=True)
    pt = body / f"n0-answer-persistent-{tag}-seed0-e80-spell.pt"
    pt.write_bytes(b"x")
    rel = str(pt.relative_to(root))
    (ob / f"n0-answer-persistent-{tag}-seed0-e80-spell.json").write_text(
        __import__("json").dumps(
            {
                "knobs": {"phase1_ckpt": rel},
                "exam_first": 1.0,
                "exam_second": 0.6,
                "retest_first": 0.7,
                "FAST-LIVE": False,
            }
        ),
        encoding="utf-8",
    )
    p = build_payload(root, tag)
    assert p["confirmed"] is True
    assert p["phase1_only_load"] is True
    assert p["legacy_outbox_no_phase1_ckpt"] is False
