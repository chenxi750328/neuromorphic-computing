import json
from pathlib import Path

from chendong_n0_g3_evidence_rollup import (
    _embed_acc_triple,
    _extract_seeds,
    _g3_exam_facts_20_headline,
    _g3_growth_metrics_headline,
    _load,
    _spell_arm_per_seed_outbox_ok,
    _spell_phase2_verify_5seed,
    build_payload,
)


def test_embed_acc_triple_extracts_exam_fields():
    row = _embed_acc_triple({"exam_first": 0.7, "exam_second": 0.4, "retest_first": 0.7, "acc_only": True})
    assert row == {
        "exam_first": 0.7,
        "exam_second": 0.4,
        "retest_first": 0.7,
        "acc_only": True,
        "weight_changed_this_process": None,
    }


def test_load_missing_returns_none(tmp_path: Path):
    assert _load(tmp_path / "missing.json") is None


def test_extract_seeds_from_single_blob():
    rows = _extract_seeds({
        "exam_first": 1.0,
        "exam_second": 0.6,
        "retest_first": 0.7,
        "FAST-LIVE": False,
        "knobs": {"seed": 0},
    })
    assert len(rows) == 1 and rows[0]["seed"] == 0


def test_g3_exam_facts_20_headline_official_gate_false():
    row = _g3_exam_facts_20_headline({
        "n_facts": 20,
        "has_neural_substrate": False,
        "arms": {"update_weights": {"exam_first": 0.7, "exam_second": 0.0, "retest_first": 0.4}},
    })
    assert row["official_gate"] is False
    assert row["n_facts"] == 20
    assert row["update_weights_triple"]["exam_first"] == 0.7


def test_g3_growth_metrics_headline_official_gate_false():
    row = _g3_growth_metrics_headline(
        {"active_day_count": 29, "active_days": ["2026-10-08", "2026-10-09"], "episodes_total": 44}
    )
    assert row["official_gate"] is False
    assert row["active_last"] == "2026-10-09"
    assert row["active_day_count"] == 29


def test_spell_phase2_verify_5seed_ok(tmp_path: Path):
    outbox = tmp_path / "outbox"
    outbox.mkdir()
    tag = "20261009"
    for s in range(5):
        (outbox / f"n0-hash-seed{s}-phase2-verify-{tag}.json").write_text(
            json.dumps({"verified": True, "scores_match": True, "recomputed": {"exam_second": 0.5}}),
            encoding="utf-8",
        )
    row = _spell_phase2_verify_5seed(outbox, tag, "hash")
    assert row["ok"] is True
    assert row["official_gate"] is False
    assert len(row["seeds"]) == 5


def test_spell_per_seed_outbox_ok(tmp_path: Path):
    outbox = tmp_path / "outbox"
    outbox.mkdir()
    tag = "20261009"
    for s in range(5):
        (outbox / f"n0-answer-persistent-{tag}-seed{s}-e80-spell-hash.json").write_text(
            json.dumps({"exam_first": 0.9, "exam_second": 0.6, "retest_first": 0.5, "FAST-LIVE": False}),
            encoding="utf-8",
        )
    row = _spell_arm_per_seed_outbox_ok(outbox, tag, "spell-hash")
    assert row["ok"] is True
    assert len(row["scores"]) == 5


def test_load_roundtrip(tmp_path: Path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert _load(p) == {"ok": True}


def test_build_payload_merges_char_and_hash(tmp_path: Path):
    root = tmp_path
    outbox = root / "chendong/data/outbox"
    outbox.mkdir(parents=True)
    tag = "20261009"
    (outbox / f"n0-answer-persistent-{tag}-seed0-e80-spell.json").write_text(
        json.dumps({
            "exam_first": 1.0,
            "exam_second": 0.6,
            "retest_first": 0.7,
            "FAST-LIVE": False,
            "knobs": {"front": "char", "seed": 0},
        }),
        encoding="utf-8",
    )
    (outbox / f"n0-answer-persistent-{tag}-seed0-e80-spell-hash.json").write_text(
        json.dumps({
            "seeds": [{"seed": 0, "exam_first": 0.9, "FAST-LIVE": False}],
            "knobs": {"front": "hash"},
        }),
        encoding="utf-8",
    )
    gm_dir = root / "chendong/data"
    gm_dir.mkdir(parents=True, exist_ok=True)
    (gm_dir / "growth-metrics.json").write_text(
        json.dumps({"active_day_count": 2, "active_days": ["2026-10-08", "2026-10-09"], "episodes_total": 1}),
        encoding="utf-8",
    )
    payload = build_payload(root, tag)
    assert payload["g3_growth_metrics_headline"]["active_day_count"] == 2
    assert "growth_metrics" in payload["sources"]
    assert len(payload["char_cross_process"]["seeds"]) == 1
    assert len(payload["hash_cross_process"]["seeds"]) == 1
    assert payload["char_cross_process"]["all_fast_live_false"] is True
    assert set(payload["sources"]) == {"char0", "hash0", "growth_metrics"}


def test_live_rollup_20261009_when_present():
    root = Path(__file__).resolve().parents[2]
    rollup = root / "chendong/data/outbox/n0-g3-evidence-rollup-20261009.json"
    if not rollup.is_file():
        return
    data = json.loads(rollup.read_text(encoding="utf-8"))
    assert "char_cross_process" in data
    if data.get("holdout_third_wording_hash"):
        assert data["holdout_third_wording_hash"].get("third_sheet_hit") is not None
    sur_h = data.get("g3_phase2_surprise_headline") or {}
    if sur_h.get("exam_second_no_ctr_mean") is not None:
        assert sur_h.get("official_gate") is False
    hold_h = data.get("g3_holdout_third_wording_headline") or {}
    if hold_h.get("hash_third_sheet_hit") is not None:
        assert hold_h.get("official_gate") is False
        raw = data.get("holdout_third_wording_hash") or {}
        assert hold_h["hash_third_sheet_hit"] == raw.get("third_sheet_hit")
    n_src = len(data.get("sources") or {})
    assert n_src >= 6
    if n_src >= 35:
        assert n_src >= 40
    assert data["hash_cross_process"]["all_fast_live_false"] is True
    if data.get("g4_embed_acc", {}).get("ewc"):
        ewc = data["g4_embed_acc"]["ewc"]
        assert ewc.get("exam_first") is not None
        assert ewc.get("acc_only") is True
        assert ewc.get("weight_changed_this_process") is False
    g4h = data.get("g4_day_headline") or {}
    if g4h.get("embed_acc", {}).get("ewc"):
        assert g4h["embed_acc"]["ewc"].get("exam_second") is not None
    k1h = data.get("g4_k1_oldbed_headline") or {}
    if k1h.get("k1_pass") and g4h.get("k1_oldbed_pass"):
        assert g4h["k1_oldbed_pass"] == k1h["k1_pass"]
    e5 = data.get("g4_embed_ewc_5seed_headline") or {}
    if e5.get("exam_second_mean") is not None:
        assert e5.get("official_gate") is False
        if g4h.get("embed_ewc_5seed_exam_second_mean") is not None:
            assert g4h["embed_ewc_5seed_exam_second_mean"] == e5["exam_second_mean"]
    if data.get("g4_pack_jia"):
        assert data["g4_pack_jia"].get("b_beats_a_on_retest") is False
    g4g = data.get("g4_n0_gate_headline") or {}
    if g4g.get("official_gate"):
        assert g4g.get("latest_ok") is True
        assert g4g.get("five_seed_n_ok") == 5
    k1 = data.get("g4_k1_oldbed_headline") or {}
    if k1.get("k1_pass"):
        assert k1.get("official_gate") is False
    if data.get("g3_board_sheet_hash_seed0"):
        assert data["g3_board_sheet_hash_seed0"].get("hits") is not None
    if data.get("g3_board_sheet_xp_seed0_compare"):
        assert data["g3_board_sheet_xp_seed0_compare"].get("hash_fewer_off_sheet_month_12") is True
    if data.get("g3_board_exam20_hash_seed0"):
        assert data["g3_board_exam20_hash_seed0"].get("exam_hits") is not None
    if data.get("g3_board_exam20_hash_5seed"):
        assert len(data["g3_board_exam20_hash_5seed"].get("seeds") or []) == 5
        h5 = data["g3_board_exam20_hash_5seed"]
        ms = h5.get("mean_second10_exam_rate")
        assert ms is not None and 0.0 <= ms <= 1.0
        s0 = (h5.get("seeds") or [{}])[0]
        assert s0.get("exam_hits") is not None and s0["exam_hits"] >= 12
    if data.get("g3_board_train_vs_board_note"):
        assert "不可直接比" in (data["g3_board_train_vs_board_note"].get("note") or "")
    cmp_ = (data.get("g3_board_exam20_xp_compare") or {})
    if cmp_.get("exam_split_seed0"):
        assert cmp_["exam_split_seed0"]["hash"]["second10_hits"] is not None
    if data.get("g3_hash_seed0_breakpoint"):
        assert data["g3_hash_seed0_breakpoint"].get("confirmed") is True
    if data.get("g3_hash_seed12_breakpoint"):
        assert data["g3_hash_seed12_breakpoint"].get("confirmed") is True
    if data.get("g3_hash_seed34_breakpoint"):
        assert data["g3_hash_seed34_breakpoint"].get("confirmed") is True
    if data.get("g3_char_seed0_breakpoint"):
        assert data["g3_char_seed0_breakpoint"].get("confirmed") is True
    if data.get("g3_char_seed12_breakpoint"):
        assert data["g3_char_seed12_breakpoint"].get("confirmed") is True
    if data.get("g3_char_seed34_breakpoint"):
        assert data["g3_char_seed34_breakpoint"].get("confirmed") is True
    if data.get("g3_hash_seed0_phase2_verify"):
        assert data["g3_hash_seed0_phase2_verify"].get("verified") is True
    if data.get("g3_char_seed0_phase2_verify"):
        assert data["g3_char_seed0_phase2_verify"].get("verified") is True
    gc = data.get("g3_goal_char_seed0_breakpoint") or {}
    if gc.get("phase1_ckpt"):
        assert "seed0-e80-spell.pt" in gc["phase1_ckpt"]
        assert gc.get("goal_breakpoint_ok") is True
    gm_h = data.get("g3_growth_metrics_headline") or {}
    if gm_h.get("active_day_count"):
        assert gm_h.get("official_gate") is False
        assert (data.get("sources") or {}).get("growth_metrics")
    s3 = data.get("g3_section3_goal_gate_headline") or {}
    if s3.get("official_gate"):
        assert s3.get("ok") is True
        assert s3.get("active_day_counts_match") is True
        assert (data.get("sources") or {}).get("section3_goal_gate")
    side = data.get("g3_hash_seed0_train_vs_board") or {}
    if side.get("board_exam_split"):
        assert side.get("train_exam_second") is not None
        assert side["board_exam_split"].get("second10_hits") is not None
    char_side = data.get("g3_char_seed0_train_vs_board") or {}
    if char_side.get("board_exam_hits") is not None:
        assert char_side.get("train_exam_second") is not None
    xp = data.get("g3_board_exam20_xp_compare") or {}
    split = xp.get("exam_split_seed0") or {}
    if split.get("char") and split.get("hash"):
        assert split["char"].get("first10_hits") is not None
        assert split["hash"].get("second10_hits") is not None
    if data.get("g3_xprocess_breakpoints_all_confirmed") is not None:
        assert data["g3_xprocess_breakpoints_all_confirmed"] is True
    goal = data.get("g3_goal_hash_seed0_breakpoint") or {}
    if goal.get("goal_breakpoint_ok") is not None:
        assert goal["goal_breakpoint_ok"] is True
        assert goal["train_path"].get("exam_second") is not None
    head = data.get("g3_board_exam20_seed0_headline") or {}
    if head.get("train_path"):
        assert head["train_path"].get("hash_exam_second") is not None
        assert head["board_bypass"].get("hash_exam_hits") is not None
    sp = data.get("g3_spell_per_seed_outbox") or {}
    if sp.get("hash", {}).get("ok"):
        assert sp["char"].get("ok") is True
        assert len(sp["hash"].get("scores") or []) == 5
    hv5 = data.get("g3_hash_spell_phase2_verify_5seed") or {}
    if hv5.get("ok"):
        assert hv5.get("official_gate") is False
        assert len(hv5.get("seeds") or []) == 5
        cv5 = data.get("g3_char_spell_phase2_verify_5seed") or {}
        assert cv5.get("ok") is True
    ex = data.get("g3_exam_facts_20_headline") or {}
    if ex.get("n_facts") == 20:
        assert ex.get("official_gate") is False
        assert (data.get("sources") or {}).get("exam_facts_latest")
