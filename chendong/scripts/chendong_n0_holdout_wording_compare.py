"""只读：合并三份五种子卷外 json，按 fact_id 汇总第三种说法整串命中率。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag


def _third_hits_by_fact(per_seed: list[dict]) -> dict[str, list[int]]:
    by_fact: dict[str, list[int]] = defaultdict(list)
    for block in per_seed:
        for it in block.get("items") or []:
            if it.get("kind") != "third":
                continue
            fid = it["fact_id"]
            by_fact[fid].append(int(it["sheet_hit"]))
    return dict(by_fact)


def _mean_hits(by_fact: dict[str, list[int]]) -> dict[str, float]:
    return {
        fid: round(sum(vals) / len(vals), 3) if vals else 0.0
        for fid, vals in sorted(by_fact.items())
    }


def _gap_list(
    baseline: dict[str, float],
    other: dict[str, float],
    *,
    baseline_key: str,
    other_key: str,
    delta_key: str,
    margin: float = 0.25,
    limit: int = 10,
) -> list[dict]:
    gaps = []
    for fid in sorted(set(baseline) | set(other)):
        b = baseline.get(fid, 0.0)
        o = other.get(fid, 0.0)
        if o + margin < b:
            gaps.append({
                "fact_id": fid,
                baseline_key: b,
                other_key: o,
                delta_key: round(b - o, 3),
            })
    gaps.sort(key=lambda x: -x[delta_key])
    return gaps[:limit]


def build_compare(payloads: dict[str, dict]) -> dict:
    arms: dict[str, dict] = {}
    for arm, blob in payloads.items():
        per = blob.get("per_seed") or []
        by_fact = _third_hits_by_fact(per)
        means = _mean_hits(by_fact)
        arms[arm] = {
            "mean_third_sheet_hit": blob.get("mean", {}).get("third_sheet_hit"),
            "per_fact_third_hit_rate": means,
        }
    spell = arms.get("spell1002", {}).get("per_fact_third_hit_rate") or {}
    cxp = arms.get("char_xprocess", {}).get("per_fact_third_hit_rate") or {}
    hx = arms.get("hash", {}).get("per_fact_third_hit_rate") or {}
    return {
        "arms": arms,
        "hash_weaker_than_spell1002": _gap_list(
            spell, hx,
            baseline_key="spell1002", other_key="hash", delta_key="delta_spell_minus_hash",
        ),
        "hash_weaker_than_char_xprocess": _gap_list(
            cxp, hx,
            baseline_key="char_xprocess", other_key="hash", delta_key="delta_char_xp_minus_hash",
        ),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    outbox = root / "chendong/data/outbox"
    tag = resolve_g3_evidence_tag(root)
    paths = {
        "spell1002": outbox / f"n0-holdout-wording-{tag}-5seed.json",
        "char_xprocess": outbox / f"n0-holdout-wording-{tag}-5seed-char-xp.json",
        "hash": outbox / f"n0-holdout-wording-{tag}-5seed-hash.json",
    }
    loaded = {}
    for arm, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        loaded[arm] = json.loads(path.read_text(encoding="utf-8"))
    compare = build_compare(loaded)
    payload = {
        "schema": f"n0-holdout-wording-compare-{tag}",
        "official_gate": False,
        "has_neural_substrate": False,
        "note": "只读合并三臂五种子卷外。第三种说法 per_fact 为各种子 sheet_hit 均值。推进面。",
        **compare,
        "sources": {k: str(v.relative_to(root)) for k, v in paths.items()},
    }
    dest = outbox / f"n0-holdout-wording-compare-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root)), "top_gap": compare["hash_weaker_than_spell1002"][:3]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
