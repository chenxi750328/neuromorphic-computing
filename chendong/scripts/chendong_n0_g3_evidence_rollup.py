"""只读：把当日 G3 推进面 outbox 收成一页 JSON，不跑训练。"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path


def _load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _embed_acc_triple(blob: dict | None) -> dict | None:
    if not blob:
        return None
    return {
        "exam_first": blob.get("exam_first"),
        "exam_second": blob.get("exam_second"),
        "retest_first": blob.get("retest_first"),
        "acc_only": blob.get("acc_only"),
        "weight_changed_this_process": blob.get("weight_changed_this_process"),
    }


def _extract_seeds(blob: dict) -> list[dict]:
    if blob.get("seeds"):
        return list(blob["seeds"])
    if "exam_first" not in blob:
        return []
    return [{
        "seed": (blob.get("knobs") or {}).get("seed"),
        "exam_first": blob["exam_first"],
        "exam_second": blob["exam_second"],
        "retest_first": blob["retest_first"],
        "FAST-LIVE": blob.get("FAST-LIVE"),
        "all_six": blob.get("all_six"),
    }]


def _spell_arm_per_seed_outbox_ok(outbox: Path, tag: str, spell_tail: str) -> dict:
    missing: list[int] = []
    scores: list[dict] = []
    for s in range(5):
        p = outbox / f"n0-answer-persistent-{tag}-seed{s}-e80-{spell_tail}.json"
        if not p.is_file():
            missing.append(s)
            continue
        blob = _load(p)
        if not blob or blob.get("exam_second") is None:
            missing.append(s)
            continue
        scores.append({
            "seed": s,
            "exam_first": blob.get("exam_first"),
            "exam_second": blob.get("exam_second"),
            "retest_first": blob.get("retest_first"),
            "FAST-LIVE": blob.get("FAST-LIVE"),
        })
    return {
        "ok": len(missing) == 0 and len(scores) == 5,
        "missing_seeds": missing or None,
        "scores": scores or None,
    }


def _spell_phase2_verify_5seed(outbox: Path, tag: str, arm: str) -> dict:
    prefix = "n0-hash-seed" if arm == "hash" else "n0-char-seed"
    missing: list[int] = []
    seeds: list[dict] = []
    for s in range(5):
        p = outbox / f"{prefix}{s}-phase2-verify-{tag}.json"
        blob = _load(p)
        if not blob:
            missing.append(s)
            continue
        seeds.append({
            "seed": s,
            "verified": blob.get("verified"),
            "scores_match": blob.get("scores_match"),
            "recomputed": blob.get("recomputed"),
            "phase1_mtime_unchanged": blob.get("phase1_mtime_unchanged"),
        })
    verified_all = len(seeds) == 5 and all(x.get("verified") for x in seeds)
    return {
        "note": "推进面 continue_answer_phase2 只读复验，不覆盖阶段一盘。≠ FAST-LIVE。",
        "official_gate": False,
        "ok": len(missing) == 0 and verified_all,
        "missing_seeds": missing or None,
        "seeds": seeds or None,
    }


def _board_exam20_seed0_headline(
    reconcile: dict | None,
    compare: dict | None,
) -> dict | None:
    if not reconcile:
        return None
    h = reconcile.get("hash_seed0_train_vs_board") or {}
    c = reconcile.get("char_seed0_train_vs_board") or {}
    split = (compare or {}).get("exam_split_seed0") or {}
    return {
        "note": "训练 exam_second 为脉冲/类门三数之一；看板为整串相等 20 考句。不可混报过门。",
        "train_path": {
            "hash_exam_second": h.get("train_exam_second"),
            "char_exam_second": c.get("train_exam_second"),
        },
        "board_bypass": {
            "hash_exam_hits": h.get("board_exam_hits"),
            "char_exam_hits": c.get("board_exam_hits"),
            "hash_exam_split": h.get("board_exam_split"),
            "char_exam_split": c.get("board_exam_split"),
        },
        "board_compare": {
            "hash_exam_exact": (compare or {}).get("hash_exam_exact"),
            "char_exam_exact": (compare or {}).get("char_exam_exact"),
            "exam_split_seed0": split or None,
        },
    }


def _g3_train_vs_board_all_seeds(reconcile: dict | None) -> dict | None:
    if not reconcile:
        return None

    def _arm_rows(prefix: str) -> list[dict]:
        rows: list[dict] = []
        s0 = reconcile.get(f"{prefix}_seed0_train_vs_board") or {}
        if s0:
            rows.append(
                {
                    "seed": 0,
                    "train_exam_second": s0.get("train_exam_second"),
                    "board_exam_hits": s0.get("board_exam_hits"),
                    "board_second10_hits": (s0.get("board_exam_split") or {}).get("second10_hits"),
                }
            )
        for block in (f"{prefix}_seed12_train_vs_board", f"{prefix}_seed34_train_vs_board"):
            for r in reconcile.get(block) or []:
                rows.append(
                    {
                        "seed": r.get("seed"),
                        "train_exam_second": r.get("train_exam_second"),
                        "board_exam_hits": r.get("board_exam_hits"),
                        "board_second10_hits": (r.get("board_exam_split") or {}).get("second10_hits"),
                    }
                )
        return rows

    return {
        "note": "跨进程 seed0–4：训练 exam_second vs 看板 20 考句命中（分报，非 FAST-LIVE）。",
        "hash": _arm_rows("hash"),
        "char": _arm_rows("char"),
    }


def _g4_embed_ewc_5seed_headline(probe: dict | None) -> dict | None:
    if not probe:
        return None
    summary = probe.get("summary") or {}
    return {
        "note": probe.get("boundary") or "EWC 两阶段 5 种子旁证。不改官方门判据。",
        "official_gate": False,
        "retest_first_mean": summary.get("retest_first_mean"),
        "retest_first_min": summary.get("retest_first_min"),
        "exam_second_mean": summary.get("exam_second_mean"),
        "exam_second_min": summary.get("exam_second_min"),
        "frozen_all": summary.get("frozen_all"),
        "seed0_matches_official": summary.get("seed0_matches_official"),
    }


def _g4_day_headline(
    embed_naive: dict | None,
    embed_ewc: dict | None,
    l0_l1: dict | None,
    pack_jia: dict | None,
    pack_yi: dict | None,
    g4_k1_probe: dict | None = None,
    embed_ewc_5seed: dict | None = None,
) -> dict | None:
    if not embed_ewc and not l0_l1:
        return None
    l0 = (l0_l1 or {}).get("arms") or {}
    k1_h = _g4_k1_oldbed_headline(g4_k1_probe)
    return {
        "note": "推进面 G4 日链摘要（embed 只读 + L0/L1 旧床）。不是整网 spell 官方门。",
        "embed_acc": {
            "naive": _embed_acc_triple(embed_naive),
            "ewc": _embed_acc_triple(embed_ewc),
        },
        "l0_l1_seed0": {
            "L0": (l0.get("L0") or [{}])[0] if l0.get("L0") else None,
            "L1": (l0.get("L1") or [{}])[0] if l0.get("L1") else None,
        },
        "pack_jia_b_beats_a_on_retest": pack_jia.get("b_beats_a_on_retest") if pack_jia else None,
        "pack_yi_ann_exam_second": (pack_yi or {}).get("ann", {}).get("exam_second") if pack_yi else None,
        "k1_oldbed_pass": k1_h.get("k1_pass") if k1_h else None,
        "embed_ewc_5seed_exam_second_mean": (
            (embed_ewc_5seed or {}).get("summary") or {}
        ).get("exam_second_mean"),
    }


def _g4_n0_gate_headline(latest: dict | None, five: dict | None) -> dict | None:
    if not latest and not five:
        return None
    return {
        "note": (
            "N0 整网 G4 门（改权 vs 不改权）。与 embed 只读 / spell 20 考句旁路分报。"
            "过门 ≠ FAST-LIVE ≠ 有基底。"
        ),
        "official_gate": True,
        "latest_ok": None if not latest else latest.get("ok"),
        "latest_seed": None if not latest else latest.get("seed"),
        "update_vs_no_train": None
        if not latest
        else {
            "exam_first": (
                latest.get("exam_first_update"),
                latest.get("exam_first_no_train"),
            ),
            "retest_first": (
                latest.get("retest_update"),
                latest.get("retest_no_train"),
            ),
        },
        "five_seed_n_ok": None if not five else five.get("n_ok"),
        "five_seed_total": None if not five else five.get("n_seeds"),
    }


def _third_sheet_hit_from_mean(mean_blob: dict | float | None) -> float | None:
    if mean_blob is None:
        return None
    if isinstance(mean_blob, dict):
        return mean_blob.get("third_sheet_hit")
    return mean_blob


def _g3_phase2_surprise_headline(surprise5: dict | None) -> dict | None:
    summary = (surprise5 or {}).get("summary")
    if not summary:
        return None
    return {
        "note": "阶段二惊讶只读诊断（5seed）。解释后10/新奇度机制，不是 FAST-LIVE 门。",
        "official_gate": False,
        "first_rise_epoch_all_1": summary.get("first_rise_epoch_all_1"),
        "n_rises_approved_mean": summary.get("n_rises_approved_mean"),
        "exam_second_no_ctr_mean": summary.get("exam_second_no_ctr_mean"),
    }


def _g3_holdout_third_wording_headline(
    hold5_hash: dict | None,
    hold5_char_xp: dict | None,
    hold5_spell: dict | None,
    hold_compare: dict | None,
) -> dict | None:
    h = _third_sheet_hit_from_mean(hold5_hash.get("mean") if hold5_hash else None)
    c = _third_sheet_hit_from_mean(hold5_char_xp.get("mean") if hold5_char_xp else None)
    s = _third_sheet_hit_from_mean(hold5_spell.get("mean") if hold5_spell else None)
    if h is None and c is None and s is None:
        return None
    weaker = (hold_compare or {}).get("hash_weaker_than_spell1002") or []
    return {
        "note": "卷外第三种说法 third_sheet_hit（5seed 均值）。与看板 20 考句旁路分报。",
        "official_gate": False,
        "hash_third_sheet_hit": h,
        "char_xprocess_third_sheet_hit": c,
        "spell1002_third_sheet_hit": s,
        "n_facts_hash_weaker_than_spell1002": len(weaker) if weaker else None,
    }


def _g3_section3_goal_gate_headline(latest: dict | None, gm: dict | None) -> dict | None:
    if not latest:
        return None
    g3 = latest.get("g3") or {}
    gm_days = (gm or {}).get("active_day_count")
    gate_days = g3.get("active_day_count")
    return {
        "note": "全景 §3 机侧完成门禁（官方）。≠ FAST-LIVE ≠ 北极星 spell 六条。",
        "official_gate": True,
        "ok": latest.get("ok"),
        "g3_ok": g3.get("ok"),
        "g4_ok": (latest.get("g4") or {}).get("ok"),
        "g5_ok": (latest.get("g5") or {}).get("ok"),
        "active_day_count": gate_days,
        "growth_metrics_active_day_count": gm_days,
        "active_day_counts_match": gm_days == gate_days if gm_days is not None else None,
        "no_backfill_ok": (g3.get("no_backfill_detail") or {}).get("ok"),
        "logged_at": latest.get("logged_at"),
    }


def _g3_exam_facts_20_headline(blob: dict | None) -> dict | None:
    if not blob:
        return None
    uw = (blob.get("arms") or {}).get("update_weights") or {}
    return {
        "note": "20 事实考卷共享库旁证（facts-body.pt）。≠ N0 spell 官方门。",
        "official_gate": False,
        "n_facts": blob.get("n_facts"),
        "update_weights_triple": {
            "exam_first": uw.get("exam_first"),
            "exam_second": uw.get("exam_second"),
            "retest_first": uw.get("retest_first"),
        },
        "has_neural_substrate": blob.get("has_neural_substrate"),
    }


def _g3_growth_metrics_headline(gm: dict | None) -> dict | None:
    if not gm:
        return None
    days = gm.get("active_days") or []
    return {
        "note": "G3 活跃日/episode 成长看板；§3 门禁读 active_days。≠ FAST-LIVE。",
        "official_gate": False,
        "active_day_count": gm.get("active_day_count"),
        "active_last": days[-1] if days else None,
        "episodes_total": gm.get("episodes_total"),
        "last_episode_at": gm.get("last_episode_at"),
    }


def _g4_k1_oldbed_headline(probe: dict | None) -> dict | None:
    if not probe:
        return None
    runs = probe.get("runs") or []
    n_pass = sum(1 for r in runs if r.get("k1_pass"))
    return {
        "note": "旧床 O34/STDP k1 仿真旁证。不是 N0 整网 G4 门。不烧 PL。",
        "official_gate": False,
        "k1_pass": f"{n_pass}/{len(runs)}" if runs else None,
        "purpose": probe.get("purpose"),
    }


def _goal_hash_seed0_breakpoint(
    train_hash0: dict | None,
    breakpoint: dict | None,
    phase2_verify: dict | None,
) -> dict | None:
    """全景§3 文案断点：哈希 seed0 只载入阶段一盘、continue_answer_phase2（机读摘要）。"""
    if not train_hash0 and not breakpoint:
        return None
    knobs = (train_hash0 or {}).get("knobs") or {}
    return {
        "note": "推进面文案断点摘要。不是 FAST-LIVE 过门、不是北极星达成声明。",
        "phase1_ckpt": knobs.get("phase1_ckpt") or ((breakpoint or {}).get("checkpoint_body")),
        "breakpoint_confirmed": None if not breakpoint else breakpoint.get("confirmed"),
        "phase1_only_load": (breakpoint or {}).get("phase1_only_load") if breakpoint else None,
        "phase2_verified": None if not phase2_verify else phase2_verify.get("verified"),
        "phase1_mtime_unchanged": None if not phase2_verify else phase2_verify.get("phase1_mtime_unchanged"),
        "train_path": {
            "exam_first": (train_hash0 or {}).get("exam_first"),
            "exam_second": (train_hash0 or {}).get("exam_second"),
            "retest_first": (train_hash0 or {}).get("retest_first"),
            "FAST-LIVE": (train_hash0 or {}).get("FAST-LIVE"),
            "all_six": (train_hash0 or {}).get("all_six"),
        },
        "goal_breakpoint_ok": bool(
            breakpoint
            and breakpoint.get("confirmed") is True
            and (phase2_verify is None or phase2_verify.get("verified") is True)
        ),
    }


def _goal_char_seed0_breakpoint(
    train_char0: dict | None,
    breakpoint: dict | None,
    phase2_verify: dict | None,
) -> dict | None:
    """字表臂 seed0 跨进程断点摘要（旁路，文案主断点仍是哈希 seed0）。"""
    if not train_char0 and not breakpoint:
        return None
    knobs = (train_char0 or {}).get("knobs") or {}
    return {
        "note": "推进面字表臂断点摘要。不是 FAST-LIVE 过门、不是北极星达成声明。",
        "phase1_ckpt": knobs.get("phase1_ckpt") or ((breakpoint or {}).get("checkpoint_body")),
        "breakpoint_confirmed": None if not breakpoint else breakpoint.get("confirmed"),
        "phase1_only_load": (breakpoint or {}).get("phase1_only_load") if breakpoint else None,
        "legacy_outbox_no_phase1_ckpt": (breakpoint or {}).get("legacy_outbox_no_phase1_ckpt"),
        "phase2_verified": None if not phase2_verify else phase2_verify.get("verified"),
        "phase1_mtime_unchanged": None if not phase2_verify else phase2_verify.get("phase1_mtime_unchanged"),
        "train_path": {
            "exam_first": (train_char0 or {}).get("exam_first"),
            "exam_second": (train_char0 or {}).get("exam_second"),
            "retest_first": (train_char0 or {}).get("retest_first"),
            "FAST-LIVE": (train_char0 or {}).get("FAST-LIVE"),
            "all_six": (train_char0 or {}).get("all_six"),
        },
        "goal_breakpoint_ok": bool(
            breakpoint
            and breakpoint.get("confirmed") is True
            and (phase2_verify is None or phase2_verify.get("verified") is True)
        ),
    }


def _xprocess_breakpoints_ok(
    hash0: dict | None,
    hash12: dict | None,
    hash34: dict | None,
    char0: dict | None,
    char12: dict | None,
    char34: dict | None,
) -> bool | None:
    blobs = (hash0, hash12, hash34, char0, char12, char34)
    if not any(blobs):
        return None
    return all(b and b.get("confirmed") is True for b in blobs)


def build_payload(root: Path, tag: str, day: str | None = None) -> dict:
    """只读合并当日 outbox；tag 形如 20261009。"""
    outbox = root / "chendong/data/outbox"
    if day is None:
        day = f"{tag[:4]}-{tag[4:6]}-{tag[6:8]}"

    hash0 = _load(outbox / f"n0-answer-persistent-{tag}-seed0-e80-spell-hash.json")
    hash12 = _load(outbox / f"n0-answer-persistent-{tag}-seed12-e80-spell-hash.json")
    hash34 = _load(outbox / f"n0-answer-persistent-{tag}-seed34-e80-spell-hash.json")
    char0 = _load(outbox / f"n0-answer-persistent-{tag}-seed0-e80-spell.json")
    char12 = _load(outbox / f"n0-answer-persistent-{tag}-seed12-e80-spell.json")
    char34 = _load(outbox / f"n0-answer-persistent-{tag}-seed34-e80-spell.json")
    hold5 = _load(outbox / f"n0-holdout-wording-{tag}-5seed.json")
    hold5_hash = _load(outbox / f"n0-holdout-wording-{tag}-5seed-hash.json")
    hold5_char_xp = _load(outbox / f"n0-holdout-wording-{tag}-5seed-char-xp.json")
    hold_compare = _load(outbox / f"n0-holdout-wording-compare-{tag}.json")
    surprise5 = _load(outbox / f"n0-phase2-surprise-probe-{tag}-5seed.json")
    embed_naive = _load(outbox / f"n0-embed-acc-{tag}-naive.json")
    embed_ewc = _load(outbox / f"n0-embed-acc-{tag}-ewc.json")
    embed_ewc_5seed = _load(outbox / "n0-embed-ewc-5seed.json")
    exam_facts_latest = _load(outbox / "exam-facts-latest.json")
    pack_jia = _load(outbox / "pack-jia-latest.json")
    pack_yi = _load(outbox / "pack-yi-latest.json")
    g4_gate = _load(outbox / "g4-n0-gate-latest.json")
    g4_gate5 = _load(outbox / "g4-n0-gate-5seed.json")
    g4_k1_probe = _load(outbox / "g4-k1-seed-probe.json")
    board_hash = _load(
        outbox / f"n0-board-sheet-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell-hash.json"
    )
    board_char_xp = _load(
        outbox / f"n0-board-sheet-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell.json"
    )
    board_month = _load(outbox / f"n0-board-month-collapse-{tag}.json")
    board_exam_hash = _load(
        outbox / f"n0-board-exam-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell-hash.json"
    )
    board_exam_char = _load(
        outbox / f"n0-board-exam-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell.json"
    )
    board_exam_cmp = _load(outbox / f"n0-board-exam-compare-{tag}.json")
    board_exam_hash5 = _load(outbox / f"n0-board-exam-probe-{tag}-hash-5seed.json")
    board_exam_char5 = _load(outbox / f"n0-board-exam-probe-{tag}-char-5seed.json")
    board_train_reconcile = _load(outbox / f"n0-board-train-exam-reconcile-{tag}.json")
    hash_seed0_bp = _load(outbox / f"n0-hash-seed0-breakpoint-confirm-{tag}.json")
    hash_seed12_bp = _load(outbox / f"n0-hash-seed12-breakpoint-confirm-{tag}.json")
    hash_seed34_bp = _load(outbox / f"n0-hash-seed34-breakpoint-confirm-{tag}.json")
    char_seed0_bp = _load(outbox / f"n0-char-seed0-breakpoint-confirm-{tag}.json")
    char_seed12_bp = _load(outbox / f"n0-char-seed12-breakpoint-confirm-{tag}.json")
    char_seed34_bp = _load(outbox / f"n0-char-seed34-breakpoint-confirm-{tag}.json")
    hash_seed0_p2v = _load(outbox / f"n0-hash-seed0-phase2-verify-{tag}.json")
    char_seed0_p2v = _load(outbox / f"n0-char-seed0-phase2-verify-{tag}.json")
    l0_l1 = _load(outbox / "l0-l1-probe-latest.json")
    growth_metrics_path = root / "chendong/data/growth-metrics.json"
    growth_metrics = _load(growth_metrics_path)
    section3_gate_path = root / "data/g3g4g5-goal-gate-latest.json"
    section3_gate = _load(section3_gate_path)

    hash_seeds: list[dict] = []
    char_seeds: list[dict] = []
    for blob in (hash0, hash12, hash34):
        hash_seeds.extend(_extract_seeds(blob) if blob else [])
    for blob in (char0, char12, char34):
        char_seeds.extend(_extract_seeds(blob) if blob else [])

    return {
        "schema": f"n0-g3-evidence-rollup-{tag}",
        "official_gate": False,
        "has_neural_substrate": False,
        "day": day,
        "note": "推进面证据汇总。不含官方三数发布。FAST-LIVE 未过则不当通过。",
        "char_cross_process": {
            "knobs": (char0 or char12 or char34 or {}).get("knobs"),
            "seeds": char_seeds,
            "all_fast_live_false": all(s.get("FAST-LIVE") is False for s in char_seeds)
            if char_seeds
            else None,
        },
        "hash_cross_process": {
            "knobs": (hash0 or hash12 or hash34 or {}).get("knobs"),
            "seeds": hash_seeds,
            "all_fast_live_false": all(s.get("FAST-LIVE") is False for s in hash_seeds)
            if hash_seeds
            else None,
        },
        "g3_spell_per_seed_outbox": {
            "note": "推进面：每种子独立 outbox（continue_answer_phase2，不覆盖阶段一盘）。≠ FAST-LIVE。",
            "official_gate": False,
            "hash": _spell_arm_per_seed_outbox_ok(outbox, tag, "spell-hash"),
            "char": _spell_arm_per_seed_outbox_ok(outbox, tag, "spell"),
        },
        "holdout_third_wording_char_spell1002": hold5.get("mean") if hold5 else None,
        "holdout_third_wording_char_xprocess": hold5_char_xp.get("mean") if hold5_char_xp else None,
        "holdout_third_wording_hash": hold5_hash.get("mean") if hold5_hash else None,
        "holdout_third_fact_gaps_hash_vs_spell1002": (
            hold_compare.get("hash_weaker_than_spell1002") if hold_compare else None
        ),
        "holdout_third_fact_gaps_hash_vs_char_xprocess": (
            hold_compare.get("hash_weaker_than_char_xprocess") if hold_compare else None
        ),
        "g3_holdout_third_wording_headline": _g3_holdout_third_wording_headline(
            hold5_hash, hold5_char_xp, hold5, hold_compare
        ),
        "phase2_surprise": surprise5.get("summary") if surprise5 else None,
        "g3_phase2_surprise_headline": _g3_phase2_surprise_headline(surprise5),
        "g4_embed_acc": {
            "object": "N0-embed",
            "note": "字向量旁路只读考试，不是整网 spell 官方门",
            "naive": _embed_acc_triple(embed_naive),
            "ewc": _embed_acc_triple(embed_ewc),
        },
        "g4_embed_ewc_5seed_headline": _g4_embed_ewc_5seed_headline(embed_ewc_5seed),
        "g4_day_headline": _g4_day_headline(
            embed_naive,
            embed_ewc,
            l0_l1,
            pack_jia,
            pack_yi,
            g4_k1_probe,
            embed_ewc_5seed,
        ),
        "g4_n0_gate_headline": _g4_n0_gate_headline(g4_gate, g4_gate5),
        "g4_k1_oldbed_headline": _g4_k1_oldbed_headline(g4_k1_probe),
        "g4_pack_jia": {
            "b_beats_a_on_retest": pack_jia.get("b_beats_a_on_retest") if pack_jia else None,
            "arms": {
                k: {
                    "exam_first": v.get("exam_first"),
                    "exam_second": v.get("exam_second"),
                    "retest_first": v.get("retest_first"),
                }
                for k, v in (pack_jia or {}).get("arms", {}).items()
                if isinstance(v, dict)
            },
        } if pack_jia else None,
        "g4_l0_l1_oldbed": (
            {
                "note": l0_l1.get("boundary"),
                "L0_seed0": (l0_l1.get("arms") or {}).get("L0", [{}])[0],
                "L1_seed0": (l0_l1.get("arms") or {}).get("L1", [{}])[0],
            }
            if l0_l1
            else None
        ),
        "g4_pack_yi": {
            "ann": (pack_yi or {}).get("ann"),
            "after_convert": (pack_yi or {}).get("after_convert"),
        } if pack_yi else None,
        "g3_board_sheet_hash_seed0": board_hash.get("summary") if board_hash else None,
        "g3_board_sheet_char_xp_seed0": board_char_xp.get("summary") if board_char_xp else None,
        "g3_board_sheet_xp_seed0_compare": (
            {
                "char": board_char_xp.get("summary"),
                "hash": board_hash.get("summary"),
                "hash_fewer_off_sheet_month_12": (
                    (board_hash.get("summary") or {}).get("off_sheet_wrong_shape", 99)
                    < (board_char_xp.get("summary") or {}).get("off_sheet_wrong_shape", -1)
                ),
            }
            if board_char_xp and board_hash
            else None
        ),
        "g3_board_exam20_hash_seed0": (
            {
                "exam_exact": board_exam_hash.get("exam_exact"),
                "teach_exact": board_exam_hash.get("teach_exact"),
                "exam_hits": board_exam_hash.get("exam_hits"),
                "teach_hits": board_exam_hash.get("teach_hits"),
                "exam_split": board_exam_hash.get("exam_split"),
                "load_meta": board_exam_hash.get("load_meta"),
            }
            if board_exam_hash
            else None
        ),
        "g3_board_exam20_char_5seed": (
            {
                "mean_exam_exact": board_exam_char5.get("mean_exam_exact"),
                "mean_teach_exact": board_exam_char5.get("mean_teach_exact"),
                "mean_second10_exam_rate": board_exam_char5.get("mean_second10_exam_rate"),
                "aggregated_from_per_seed_probes": board_exam_char5.get(
                    "aggregated_from_per_seed_probes"
                ),
                "seeds": board_exam_char5.get("seeds"),
            }
            if board_exam_char5
            else None
        ),
        "g3_board_train_vs_board_note": board_train_reconcile if board_train_reconcile else None,
        "g3_hash_seed0_train_vs_board": (
            board_train_reconcile.get("hash_seed0_train_vs_board")
            if board_train_reconcile
            else None
        ),
        "g3_char_seed0_train_vs_board": (
            board_train_reconcile.get("char_seed0_train_vs_board")
            if board_train_reconcile
            else None
        ),
        "g3_hash_seed12_train_vs_board": (
            board_train_reconcile.get("hash_seed12_train_vs_board")
            if board_train_reconcile
            else None
        ),
        "g3_char_seed12_train_vs_board": (
            board_train_reconcile.get("char_seed12_train_vs_board")
            if board_train_reconcile
            else None
        ),
        "g3_hash_seed34_train_vs_board": (
            board_train_reconcile.get("hash_seed34_train_vs_board")
            if board_train_reconcile
            else None
        ),
        "g3_char_seed34_train_vs_board": (
            board_train_reconcile.get("char_seed34_train_vs_board")
            if board_train_reconcile
            else None
        ),
        "g3_hash_seed0_breakpoint": (
            {
                "confirmed": hash_seed0_bp.get("confirmed"),
                "exam_second_train_path": hash_seed0_bp.get("exam_second"),
                "FAST-LIVE": hash_seed0_bp.get("FAST-LIVE"),
            }
            if hash_seed0_bp
            else None
        ),
        "g3_hash_seed12_breakpoint": (
            {
                "confirmed": hash_seed12_bp.get("confirmed"),
                "seeds": hash_seed12_bp.get("seeds"),
            }
            if hash_seed12_bp
            else None
        ),
        "g3_hash_seed34_breakpoint": (
            {
                "confirmed": hash_seed34_bp.get("confirmed"),
                "seeds": hash_seed34_bp.get("seeds"),
            }
            if hash_seed34_bp
            else None
        ),
        "g3_char_seed0_breakpoint": (
            {
                "confirmed": char_seed0_bp.get("confirmed"),
                "phase1_only_load": char_seed0_bp.get("phase1_only_load"),
                "legacy_outbox_no_phase1_ckpt": char_seed0_bp.get("legacy_outbox_no_phase1_ckpt"),
                "exam_second_train_path": char_seed0_bp.get("exam_second"),
                "FAST-LIVE": char_seed0_bp.get("FAST-LIVE"),
            }
            if char_seed0_bp
            else None
        ),
        "g3_char_seed12_breakpoint": (
            {
                "confirmed": char_seed12_bp.get("confirmed"),
                "seeds": char_seed12_bp.get("seeds"),
            }
            if char_seed12_bp
            else None
        ),
        "g3_char_seed34_breakpoint": (
            {
                "confirmed": char_seed34_bp.get("confirmed"),
                "seeds": char_seed34_bp.get("seeds"),
            }
            if char_seed34_bp
            else None
        ),
        "g3_hash_seed0_phase2_verify": (
            {
                "verified": hash_seed0_p2v.get("verified"),
                "scores_match": hash_seed0_p2v.get("scores_match"),
                "recomputed": hash_seed0_p2v.get("recomputed"),
                "phase1_mtime_unchanged": hash_seed0_p2v.get("phase1_mtime_unchanged"),
            }
            if hash_seed0_p2v
            else None
        ),
        "g3_char_seed0_phase2_verify": (
            {
                "verified": char_seed0_p2v.get("verified"),
                "scores_match": char_seed0_p2v.get("scores_match"),
                "recomputed": char_seed0_p2v.get("recomputed"),
                "phase1_mtime_unchanged": char_seed0_p2v.get("phase1_mtime_unchanged"),
            }
            if char_seed0_p2v
            else None
        ),
        "g3_hash_spell_phase2_verify_5seed": _spell_phase2_verify_5seed(outbox, tag, "hash"),
        "g3_char_spell_phase2_verify_5seed": _spell_phase2_verify_5seed(outbox, tag, "char"),
        "g3_goal_hash_seed0_breakpoint": _goal_hash_seed0_breakpoint(
            hash0, hash_seed0_bp, hash_seed0_p2v
        ),
        "g3_goal_char_seed0_breakpoint": _goal_char_seed0_breakpoint(
            char0, char_seed0_bp, char_seed0_p2v
        ),
        "g3_growth_metrics_headline": _g3_growth_metrics_headline(growth_metrics),
        "g3_section3_goal_gate_headline": _g3_section3_goal_gate_headline(
            section3_gate, growth_metrics
        ),
        "g3_exam_facts_20_headline": _g3_exam_facts_20_headline(exam_facts_latest),
        "g3_board_exam20_hash_5seed": (
            {
                "mean_exam_exact": board_exam_hash5.get("mean_exam_exact"),
                "mean_teach_exact": board_exam_hash5.get("mean_teach_exact"),
                "mean_second10_exam_rate": board_exam_hash5.get("mean_second10_exam_rate"),
                "aggregated_from_per_seed_probes": board_exam_hash5.get(
                    "aggregated_from_per_seed_probes"
                ),
                "seeds": board_exam_hash5.get("seeds"),
            }
            if board_exam_hash5
            else None
        ),
        "g3_board_exam20_xp_compare": board_exam_cmp if board_exam_cmp else None,
        "g3_board_exam20_seed0_headline": _board_exam20_seed0_headline(
            board_train_reconcile, board_exam_cmp
        ),
        "g3_train_vs_board_all_seeds": _g3_train_vs_board_all_seeds(board_train_reconcile),
        "g3_xprocess_breakpoints_all_confirmed": _xprocess_breakpoints_ok(
            hash_seed0_bp,
            hash_seed12_bp,
            hash_seed34_bp,
            char_seed0_bp,
            char_seed12_bp,
            char_seed34_bp,
        ),
        "g3_board_exam20_char_xp_seed0": (
            {
                "exam_exact": board_exam_char.get("exam_exact"),
                "teach_exact": board_exam_char.get("teach_exact"),
                "exam_hits": board_exam_char.get("exam_hits"),
                "teach_hits": board_exam_char.get("teach_hits"),
            }
            if board_exam_char
            else None
        ),
        "g3_board_month_spell_default": {
            "checkpoint": board_month.get("checkpoint"),
            "summary": {
                "hits": sum(1 for a in (board_month.get("asks") or []) if a.get("hit")),
                "n_asks": len(board_month.get("asks") or []),
            },
        } if board_month else None,
        "sources": {
            k: str(v.relative_to(root))
            for k, v in {
                "char0": outbox / f"n0-answer-persistent-{tag}-seed0-e80-spell.json",
                "char12": outbox / f"n0-answer-persistent-{tag}-seed12-e80-spell.json",
                "char34": outbox / f"n0-answer-persistent-{tag}-seed34-e80-spell.json",
                "hash0": outbox / f"n0-answer-persistent-{tag}-seed0-e80-spell-hash.json",
                "hash12": outbox / f"n0-answer-persistent-{tag}-seed12-e80-spell-hash.json",
                "hash34": outbox / f"n0-answer-persistent-{tag}-seed34-e80-spell-hash.json",
                "holdout5": outbox / f"n0-holdout-wording-{tag}-5seed.json",
                "holdout5_hash": outbox / f"n0-holdout-wording-{tag}-5seed-hash.json",
                "holdout5_char_xp": outbox / f"n0-holdout-wording-{tag}-5seed-char-xp.json",
                "holdout_compare": outbox / f"n0-holdout-wording-compare-{tag}.json",
                "surprise5": outbox / f"n0-phase2-surprise-probe-{tag}-5seed.json",
                "embed_acc_naive": outbox / f"n0-embed-acc-{tag}-naive.json",
                "embed_acc_ewc": outbox / f"n0-embed-acc-{tag}-ewc.json",
                "embed_ewc_5seed": outbox / "n0-embed-ewc-5seed.json",
                "exam_facts_latest": outbox / "exam-facts-latest.json",
                "pack_jia": outbox / "pack-jia-latest.json",
                "pack_yi": outbox / "pack-yi-latest.json",
                "g4_n0_gate_latest": outbox / "g4-n0-gate-latest.json",
                "g4_n0_gate_5seed": outbox / "g4-n0-gate-5seed.json",
                "g4_k1_seed_probe": outbox / "g4-k1-seed-probe.json",
                "board_hash_seed0": outbox
                / f"n0-board-sheet-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell-hash.json",
                "board_char_xp_seed0": outbox
                / f"n0-board-sheet-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell.json",
                "board_month": outbox / f"n0-board-month-collapse-{tag}.json",
                "board_exam_hash": outbox
                / f"n0-board-exam-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell-hash.json",
                "board_exam_char": outbox
                / f"n0-board-exam-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell.json",
                "board_exam_compare": outbox / f"n0-board-exam-compare-{tag}.json",
                "board_exam_hash5": outbox / f"n0-board-exam-probe-{tag}-hash-5seed.json",
                "board_exam_char5": outbox / f"n0-board-exam-probe-{tag}-char-5seed.json",
                "board_train_reconcile": outbox / f"n0-board-train-exam-reconcile-{tag}.json",
                "hash_seed0_breakpoint": outbox / f"n0-hash-seed0-breakpoint-confirm-{tag}.json",
                "hash_seed12_breakpoint": outbox / f"n0-hash-seed12-breakpoint-confirm-{tag}.json",
                "hash_seed34_breakpoint": outbox / f"n0-hash-seed34-breakpoint-confirm-{tag}.json",
                "char_seed0_breakpoint": outbox / f"n0-char-seed0-breakpoint-confirm-{tag}.json",
                "char_seed12_breakpoint": outbox / f"n0-char-seed12-breakpoint-confirm-{tag}.json",
                "char_seed34_breakpoint": outbox / f"n0-char-seed34-breakpoint-confirm-{tag}.json",
                "hash_seed0_phase2_verify": outbox / f"n0-hash-seed0-phase2-verify-{tag}.json",
                "char_seed0_phase2_verify": outbox / f"n0-char-seed0-phase2-verify-{tag}.json",
                "l0_l1_probe": outbox / "l0-l1-probe-latest.json",
                "growth_metrics": growth_metrics_path,
                "section3_goal_gate": section3_gate_path,
            }.items()
            if v.is_file()
        },
    }


def main() -> None:
    from chendong_g3_evidence_tag import resolve_g3_evidence_tag

    root = Path(__file__).resolve().parents[2]
    tag = resolve_g3_evidence_tag(root)
    day = f"{tag[:4]}-{tag[4:6]}-{tag[6:8]}"
    payload = build_payload(root, tag, day=day)
    dest = root / "chendong/data/outbox" / f"n0-g3-evidence-rollup-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root)), "sources": len(payload["sources"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
