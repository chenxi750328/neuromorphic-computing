from chendong_exam_facts import _facts
from chendong_n0_holdout_wording_probe import COMPOSE, THIRDS, char_xprocess_ckpt, hash_ckpt, spell_ckpt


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
    assert hash_ckpt(2) == "n0-answer-persistent-20261009-seed2-e80-spell-hash.pt"


def test_char_xprocess_ckpt_same_day_as_hash():
    assert char_xprocess_ckpt(1) == "n0-answer-persistent-20261009-seed1-e80-spell.pt"
