from chendong_n0_g3_evidence_rollup import (
    _board_exam20_seed0_headline,
    _goal_hash_seed0_breakpoint,
    _xprocess_breakpoints_ok,
)


def test_headline_merges_train_and_board():
    h = _board_exam20_seed0_headline(
        {
            "hash_seed0_train_vs_board": {
                "train_exam_second": 0.8,
                "board_exam_hits": 14,
            },
            "char_seed0_train_vs_board": {
                "train_exam_second": 0.6,
                "board_exam_hits": 13,
            },
        },
        {"hash_exam_exact": 0.7, "char_exam_exact": 0.65, "exam_split_seed0": {"hash": {"second10_hits": 8}}},
    )
    assert h["train_path"]["hash_exam_second"] == 0.8
    assert h["board_bypass"]["char_exam_hits"] == 13
    assert h["board_compare"]["hash_exam_exact"] == 0.7


def test_goal_hash_seed0_breakpoint_ok():
    g = _goal_hash_seed0_breakpoint(
        {"exam_first": 0.9, "exam_second": 0.8, "retest_first": 0.6, "FAST-LIVE": False, "knobs": {"phase1_ckpt": "a.pt"}},
        {"confirmed": True, "phase1_only_load": True, "checkpoint_body": "a.pt"},
        {"verified": True, "phase1_mtime_unchanged": True},
    )
    assert g["goal_breakpoint_ok"] is True
    assert g["train_path"]["exam_second"] == 0.8


def test_xprocess_breakpoints_all_true():
    ok = _xprocess_breakpoints_ok(
        {"confirmed": True},
        {"confirmed": True},
        {"confirmed": True},
        {"confirmed": True},
        {"confirmed": True},
        {"confirmed": True},
    )
    assert ok is True
