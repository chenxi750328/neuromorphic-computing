from chendong_n0_g3_evidence_rollup import (
    _board_exam20_seed0_headline,
    _g3_holdout_third_wording_headline,
    _g3_phase2_surprise_headline,
    _g3_train_vs_board_all_seeds,
    _g4_day_headline,
    _g4_embed_ewc_5seed_headline,
    _g4_k1_oldbed_headline,
    _g4_n0_gate_headline,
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


def test_g3_train_vs_board_all_seeds_flattens_reconcile():
    m = _g3_train_vs_board_all_seeds(
        {
            "hash_seed0_train_vs_board": {"train_exam_second": 0.8, "board_exam_hits": 14, "board_exam_split": {"second10_hits": 8}},
            "hash_seed12_train_vs_board": [{"seed": 1, "train_exam_second": 0.6, "board_exam_hits": 11, "board_exam_split": {"second10_hits": 6}}],
            "hash_seed34_train_vs_board": [],
            "char_seed0_train_vs_board": {"train_exam_second": 0.6, "board_exam_hits": 13},
            "char_seed12_train_vs_board": [],
            "char_seed34_train_vs_board": [],
        }
    )
    assert len(m["hash"]) == 2
    assert m["hash"][0]["board_exam_hits"] == 14
    assert m["hash"][1]["seed"] == 1


def test_g3_phase2_surprise_headline_not_gate():
    h = _g3_phase2_surprise_headline(
        {"summary": {"first_rise_epoch_all_1": True, "exam_second_no_ctr_mean": 0.02}}
    )
    assert h["official_gate"] is False
    assert h["first_rise_epoch_all_1"] is True


def test_g3_holdout_headline_merges_three_arms():
    h = _g3_holdout_third_wording_headline(
        {"mean": {"third_sheet_hit": 1.2}},
        {"mean": {"third_sheet_hit": 6.8}},
        {"mean": {"third_sheet_hit": 10.4}},
        {"hash_weaker_than_spell1002": [{"fact_id": "f00"}]},
    )
    assert h["official_gate"] is False
    assert h["hash_third_sheet_hit"] == 1.2
    assert h["n_facts_hash_weaker_than_spell1002"] == 1


def test_g4_k1_oldbed_headline_not_official_gate():
    h = _g4_k1_oldbed_headline({"runs": [{"k1_pass": True}, {"k1_pass": True}]})
    assert h["official_gate"] is False
    assert h["k1_pass"] == "2/2"


def test_g4_embed_ewc_5seed_headline_is_side_evidence():
    h = _g4_embed_ewc_5seed_headline(
        {"summary": {"exam_second_mean": 0.36, "frozen_all": True, "seed0_matches_official": True}}
    )
    assert h["official_gate"] is False
    assert h["exam_second_mean"] == 0.36
    assert h["frozen_all"] is True


def test_g4_n0_gate_headline_marks_official():
    h = _g4_n0_gate_headline(
        {"ok": True, "seed": 0, "exam_first_update": 0.7, "exam_first_no_train": 0.1},
        {"n_ok": 5, "n_seeds": 5},
    )
    assert h["official_gate"] is True
    assert h["five_seed_n_ok"] == 5


def test_g4_day_headline_merges_embed_and_l0():
    h = _g4_day_headline(
        {"exam_first": 0.2, "exam_second": 0.2, "retest_first": 0.2, "acc_only": True},
        {"exam_first": 0.7, "exam_second": 0.4, "retest_first": 0.7, "acc_only": True, "weight_changed_this_process": False},
        {"arms": {"L0": [{"exam_first": 0.7}], "L1": [{"exam_first": 0.1}]}},
        {"b_beats_a_on_retest": False},
        {"ann": {"exam_second": 0.2}, "ok": True},
        {"runs": [{"k1_pass": True}, {"k1_pass": True}]},
    )
    assert h["embed_acc"]["ewc"]["exam_second"] == 0.4
    assert h["l0_l1_seed0"]["L0"]["exam_first"] == 0.7
    assert h["pack_jia_b_beats_a_on_retest"] is False
    assert h["pack_yi_ann_exam_second"] == 0.2
    assert h["k1_oldbed_pass"] == "2/2"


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
