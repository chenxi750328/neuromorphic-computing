from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag


def test_resolve_prefers_spell_hash_body_tag():
    root = Path(__file__).resolve().parents[2]
    body = root / "chendong/data/body/n0-answer-persistent-20261009-seed0-e80-spell-hash.pt"
    if not body.is_file():
        return
    assert resolve_g3_evidence_tag(root) == "20261009"
