from chendong_n0_board_exam_compare import build_compare


def test_build_compare_splits_hits():
    char = {
        "exam_exact": 0.5,
        "exam_rows": [
            {"fact_id": "f00", "exact": True},
            {"fact_id": "f01", "exact": False},
        ],
    }
    hx = {
        "exam_exact": 0.5,
        "exam_rows": [
            {"fact_id": "f00", "exact": False},
            {"fact_id": "f01", "exact": True},
        ],
    }
    out = build_compare(char, hx)
    assert out["char_only_hits"] == ["f00"]
    assert out["hash_only_hits"] == ["f01"]
