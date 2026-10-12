from pathlib import Path

from chendong_exam_facts import _facts
from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_holdout_wording_probe import (
    COMPOSE,
    THIRDS,
    char_xprocess_ckpt,
    hash_ckpt,
    holdout_outbox,
    spell_ckpt,
)


def test_thirds_cover_every_fact_once_and_never_reuse_sheet_sentences():
    rows = _facts()
    sheet = {s for r in rows for s in (r["teach"], r["exam"])}
    ids = [fid for fid, _ in THIRDS]
    assert sorted(ids) == sorted(r["id"] for r in rows)
    assert len(set(ids)) == len(ids)
    assert not ({text for _, text in THIRDS} & sheet)


def test_compose_answers_are_not_the_one_month_fact():
    month = next(r for r in _facts() if r["id"] == "f04")
    assert all(world != month["answer"] for _, world in COMPOSE)


def test_spell_ckpt_uses_approved_knob_suffix():
    assert spell_ckpt(3) == "n0-answer-spell-20261002-seed3-e80-prev-w-ctr0.5-ctrspk-ctr2.pt"


def test_hash_ckpt_points_at_persistent_cross_process_body():
    tag = resolve_g3_evidence_tag()
    assert hash_ckpt(2) == f"n0-answer-persistent-{tag}-seed2-e80-spell-hash.pt"


def test_char_xprocess_ckpt_same_day_as_hash():
    tag = resolve_g3_evidence_tag()
    assert char_xprocess_ckpt(1) == f"n0-answer-persistent-{tag}-seed1-e80-spell.pt"


def test_holdout_outbox_follows_evidence_tag_and_n0_ckpt_tag():
    root = Path(__file__).resolve().parents[2]
    tag = resolve_g3_evidence_tag(root)
    assert holdout_outbox(root, tag).name == f"n0-holdout-wording-{tag}.json"
    assert holdout_outbox(root, tag, five_seed=True, suffix="-hash").name == (
        f"n0-holdout-wording-{tag}-5seed-hash.json"
    )
    src = (Path(__file__).resolve().parent / "chendong_n0_holdout_wording_probe.py").read_text(
        encoding="utf-8"
    )
    assert "resolve_g3_evidence_tag" in src
    assert 'n0-holdout-wording-20261009-5seed' not in src
