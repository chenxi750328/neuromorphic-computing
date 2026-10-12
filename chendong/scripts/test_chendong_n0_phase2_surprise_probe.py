from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_phase2_surprise_probe import _first_rise, phase1_ckpt_path, surprise_outbox_path


def test_first_rise_detects_second_epoch_bump():
    assert _first_rise([0.7, 0.75, 0.6]) == 1


def test_first_rise_none_when_strictly_down():
    assert _first_rise([0.8, 0.7, 0.6]) is None


def test_first_rise_single_value():
    assert _first_rise([0.5]) is None


def test_phase1_ckpt_path_matches_hash_persistent_naming():
    p = phase1_ckpt_path(2)
    tag = resolve_g3_evidence_tag()
    assert p.name == f"n0-answer-persistent-{tag}-seed2-e80-spell-hash.pt"
    assert "chendong/data/body" in str(p)


def test_surprise_outbox_follows_evidence_tag():
    root = Path(__file__).resolve().parents[2]
    tag = resolve_g3_evidence_tag(root)
    p = surprise_outbox_path(root, tag, 0)
    assert p.name == f"n0-phase2-surprise-probe-{tag}-seed0.json"
    src = (Path(__file__).resolve().parent / "chendong_n0_phase2_surprise_probe.py").read_text(
        encoding="utf-8"
    )
    assert "n0-phase2-surprise-probe-20261009-seed" not in src
