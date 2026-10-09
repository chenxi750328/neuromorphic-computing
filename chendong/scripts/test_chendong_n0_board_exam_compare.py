from chendong_n0_board_exam_compare import build_compare


def test_build_compare_splits_hits():
    char = {
        "exam_exact": 0.5,
        "exam_rows": [
            {"fact_id": "f00", "label": 0, "exact": True, "gold": "A", "spelled": "A"},
            {"fact_id": "f01", "label": 1, "exact": False, "gold": "B", "spelled": "X"},
            {"fact_id": "f02", "label": 12, "exact": False, "gold": "C", "spelled": "Y"},
        ],
    }
    hx = {
        "exam_exact": 0.5,
        "exam_rows": [
            {"fact_id": "f00", "exact": False, "gold": "A", "spelled": "Z"},
            {"fact_id": "f01", "exact": True, "gold": "B", "spelled": "B"},
            {"fact_id": "f02", "exact": False, "gold": "C", "spelled": "Y"},
        ],
    }
    out = build_compare(char, hx)
    assert out["char_only_hits"] == ["f00"]
    assert out["hash_only_hits"] == ["f01"]
    assert len(out["both_miss_detail"]) == 1
    assert out["both_miss_detail"][0]["fact_id"] == "f02"
    assert out["exam_split_seed0"]["char"]["first10_hits"] == 1
