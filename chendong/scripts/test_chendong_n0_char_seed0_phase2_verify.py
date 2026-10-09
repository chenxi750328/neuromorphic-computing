import json
from pathlib import Path
from unittest.mock import patch

from chendong_n0_char_seed0_phase2_verify import build_payload


def test_build_payload_verified_when_scores_match(tmp_path: Path):
    root = tmp_path
    tag = "20261009"
    body = root / "chendong/data/body"
    ob = root / "chendong/data/outbox"
    body.mkdir(parents=True)
    ob.mkdir(parents=True)
    ckpt = body / f"n0-answer-persistent-{tag}-seed0-e80-spell.pt"
    ckpt.write_bytes(b"stub")
    (ob / f"n0-answer-persistent-{tag}-seed0-e80-spell.json").write_text(
        json.dumps({"exam_first": 1.0, "exam_second": 0.6, "retest_first": 0.7, "FAST-LIVE": False}),
        encoding="utf-8",
    )
    fake_p2 = {
        "exam_first": 1.0,
        "exam_second": 0.6,
        "retest_first": 0.7,
        "replayed_first_ten": False,
        "six_checks": {"FAST-LIVE": False},
    }
    with patch("chendong_n0_char_seed0_phase2_verify.torch.load", return_value={"phase_done": 1}), patch(
        "chendong_n0_char_seed0_phase2_verify.continue_answer_phase2", return_value=fake_p2
    ):
        p = build_payload(root, tag)
    assert p["verified"] is True
    assert p["phase1_mtime_unchanged"] is True
    assert p["official_gate"] is False
