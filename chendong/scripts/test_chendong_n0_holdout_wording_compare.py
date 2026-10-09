from chendong_n0_holdout_wording_compare import _mean_hits, _third_hits_by_fact, build_compare


def test_third_hits_by_fact_groups_seeds():
    per = [
        {"items": [{"kind": "third", "fact_id": "f00", "sheet_hit": 1}]},
        {"items": [{"kind": "third", "fact_id": "f00", "sheet_hit": 0}]},
    ]
    assert _mean_hits(_third_hits_by_fact(per))["f00"] == 0.5


def test_build_compare_flags_hash_gap():
    spell = {
        "mean": {"third_sheet_hit": 10.0},
        "per_seed": [{"items": [{"kind": "third", "fact_id": "f04", "sheet_hit": 1}]}] * 2,
    }
    weak = {
        "mean": {"third_sheet_hit": 1.0},
        "per_seed": [{"items": [{"kind": "third", "fact_id": "f04", "sheet_hit": 0}]}] * 2,
    }
    cxp = {
        "mean": {"third_sheet_hit": 8.0},
        "per_seed": [{"items": [{"kind": "third", "fact_id": "f04", "sheet_hit": 1}]}] * 2,
    }
    out = build_compare({"spell1002": spell, "char_xprocess": cxp, "hash": weak})
    assert out["hash_weaker_than_spell1002"][0]["fact_id"] == "f04"
    assert out["hash_weaker_than_char_xprocess"][0]["fact_id"] == "f04"
