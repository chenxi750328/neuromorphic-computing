import json
import subprocess
from pathlib import Path


CHECKPOINT_REQUIRED_KEYS = (
    "goal_hash_seed0_breakpoint_ok",
    "g3_goal_hash_seed0_breakpoint",
    "xprocess_breakpoints_all_confirmed",
    "spell_train_all_fast_live_false",
    "g3_growth_metrics_headline",
    "g3_section3_goal_gate_official",
    "g3_exam_facts_20_headline",
    "g3_board_exam20_xp_compare_headline",
    "g4_n0_gate_official",
    "rollup_meta",
)


def test_checkpoint_script_fast_path_exits_zero():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_g3_hash_seed0_checkpoint.sh"
    r = subprocess.run(["bash", str(sh)], cwd=root, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert "confirmed" in r.stdout
    assert "sources" in r.stdout
    assert "n0-char-seed0-breakpoint" in r.stdout
    assert "goal_hash_seed0_breakpoint_ok" in r.stdout
    assert "g3_board_exam_seed0" in r.stdout
    assert "g3_hash_5seed_mean_exam" in r.stdout
    assert "g4_n0_gate_official" in r.stdout
    summary = [
        ln for ln in r.stdout.splitlines() if ln.startswith("{") and "goal_hash_seed0_breakpoint_ok" in ln
    ][-1]
    payload = json.loads(summary)
    for key in CHECKPOINT_REQUIRED_KEYS:
        assert key in payload, f"missing checkpoint key {key}"
    meta = payload["rollup_meta"]
    assert meta.get("official_gate") is False
    assert (meta.get("sources_n") or 0) >= 40
    assert payload["goal_hash_seed0_breakpoint_ok"] is True
    goal = payload.get("g3_goal_hash_seed0_breakpoint") or {}
    ckpt = goal.get("phase1_ckpt") or ""
    assert "seed0-e80-spell-hash.pt" in ckpt
    gchar = payload.get("g3_goal_char_seed0_breakpoint") or {}
    if gchar.get("goal_breakpoint_ok") is not None:
        assert payload.get("goal_char_seed0_breakpoint_ok") is True
        assert "seed0-e80-spell.pt" in (gchar.get("phase1_ckpt") or "")
    assert payload["xprocess_breakpoints_all_confirmed"] is True
    assert payload["spell_train_all_fast_live_false"] is True
    assert payload["g3_hash_5seed_mean_exam"] is not None
    assert payload["g3_char_5seed_mean_exam"] is not None
    assert payload.get("g3_hash_5seed_from_probes") is True
    assert payload.get("g3_char_5seed_from_probes") is True
    xp_h = payload.get("g3_board_exam20_xp_compare_headline") or {}
    if xp_h.get("n_char_only") is not None:
        assert xp_h.get("official_gate") is False
        assert xp_h.get("hash_exam_exact") is not None
    gate = payload.get("g4_n0_gate_official") or {}
    assert gate.get("latest_ok") is True
    assert gate.get("five_seed_n_ok") == 5
    k1 = payload.get("g4_k1_oldbed") or {}
    if k1.get("k1_pass"):
        assert k1.get("official_gate") is False
        assert k1["k1_pass"] == "5/5"
    hold = payload.get("g3_holdout_third_wording") or {}
    if hold.get("hash_third_sheet_hit") is not None:
        assert hold.get("official_gate") is False
        assert hold["hash_third_sheet_hit"] >= 0
    sur = payload.get("g3_phase2_surprise") or {}
    if sur.get("exam_second_no_ctr_mean") is not None:
        assert sur.get("official_gate") is False
    e5 = payload.get("g4_embed_ewc_5seed") or {}
    if e5.get("exam_second_mean") is not None:
        assert e5.get("official_gate") is False
        assert e5.get("frozen_all") is True
    head = payload.get("g3_board_exam20_seed0_headline") or {}
    if head.get("board_bypass"):
        assert head["board_bypass"].get("hash_exam_hits") is not None
        assert head["train_path"].get("hash_exam_second") is not None
    matrix = payload.get("g3_train_vs_board_all_seeds") or {}
    if matrix.get("hash"):
        assert matrix["hash"][0].get("board_exam_hits") is not None
    latest = root / "chendong/data/outbox/n0-g3-checkpoint-latest.json"
    assert latest.is_file(), "checkpoint should write n0-g3-checkpoint-latest.json"
    on_disk = json.loads(latest.read_text(encoding="utf-8"))
    assert on_disk.get("schema") == "n0-g3-checkpoint-latest"
    assert on_disk.get("goal_hash_seed0_breakpoint_ok") == payload["goal_hash_seed0_breakpoint_ok"]
    assert on_disk.get("g3_goal_hash_seed0_breakpoint") == payload.get("g3_goal_hash_seed0_breakpoint")
    gm = payload.get("g3_growth_metrics_headline") or {}
    assert gm.get("official_gate") is False
    assert (gm.get("active_day_count") or 0) >= 29
    growth_path = root / "chendong/data/growth-metrics.json"
    if growth_path.is_file():
        growth = json.loads(growth_path.read_text(encoding="utf-8"))
        days = growth.get("active_days") or []
        expected_last = days[-1] if days else growth.get("active_last")
        if expected_last:
            assert gm.get("active_last") == expected_last
    p2v = payload.get("g3_hash_seed0_phase2_verify") or {}
    assert p2v.get("verified") is True
    assert p2v.get("scores_match") is True
    cp2 = payload.get("g3_char_seed0_phase2_verify") or {}
    if cp2:
        assert cp2.get("verified") is True
        assert cp2.get("scores_match") is True
    s3 = payload.get("g3_section3_goal_gate_official") or {}
    if s3.get("official_gate"):
        assert s3.get("ok") is True
        assert s3.get("active_day_counts_match") is True
    spell5 = payload.get("g3_spell_per_seed_outbox") or {}
    if spell5.get("hash", {}).get("ok") is True:
        assert spell5.get("char", {}).get("ok") is True
        assert len(spell5["hash"].get("scores") or []) == 5
    hv5 = payload.get("g3_hash_spell_phase2_verify_5seed") or {}
    if hv5.get("ok") is True:
        assert len(hv5.get("seeds") or []) == 5
        cv5 = payload.get("g3_char_spell_phase2_verify_5seed") or {}
        assert cv5.get("ok") is True


def test_xprocess_checkpoint_alias_exits_zero():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_g3_xprocess_checkpoint.sh"
    r = subprocess.run(["bash", str(sh)], cwd=root, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert "n0-hash-seed34-breakpoint" in r.stdout
