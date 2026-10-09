"""只读：把当日 G3 推进面 outbox 收成一页 JSON，不跑训练。"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path


def _load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    outbox = root / "chendong/data/outbox"
    day = date.today().isoformat()
    tag = day.replace("-", "")

    hash0 = _load(outbox / f"n0-answer-persistent-{tag}-seed0-e80-spell-hash.json")
    hash12 = _load(outbox / f"n0-answer-persistent-{tag}-seed12-e80-spell-hash.json")
    hash34 = _load(outbox / f"n0-answer-persistent-{tag}-seed34-e80-spell-hash.json")
    hold5 = _load(outbox / f"n0-holdout-wording-{tag}-5seed.json")
    surprise5 = _load(outbox / f"n0-phase2-surprise-probe-{tag}-5seed.json")

    hash_seeds = []
    for blob in (hash0, hash12, hash34):
        if not blob:
            continue
        if blob.get("seeds"):
            hash_seeds.extend(blob["seeds"])
        elif "exam_first" in blob:
            hash_seeds.append({
                "seed": (blob.get("knobs") or {}).get("seed"),
                "exam_first": blob["exam_first"],
                "exam_second": blob["exam_second"],
                "retest_first": blob["retest_first"],
                "FAST-LIVE": blob.get("FAST-LIVE"),
                "all_six": blob.get("all_six"),
            })

    payload = {
        "schema": f"n0-g3-evidence-rollup-{tag}",
        "official_gate": False,
        "has_neural_substrate": False,
        "day": day,
        "note": "推进面证据汇总。不含官方三数发布。FAST-LIVE 未过则不当通过。",
        "hash_cross_process": {
            "knobs": (hash0 or hash12 or hash34 or {}).get("knobs"),
            "seeds": hash_seeds,
            "all_fast_live_false": all(s.get("FAST-LIVE") is False for s in hash_seeds)
            if hash_seeds
            else None,
        },
        "holdout_third_wording": hold5.get("mean") if hold5 else None,
        "phase2_surprise": surprise5.get("summary") if surprise5 else None,
        "sources": {
            k: str(v.relative_to(root))
            for k, v in {
                "hash0": outbox / f"n0-answer-persistent-{tag}-seed0-e80-spell-hash.json",
                "hash12": outbox / f"n0-answer-persistent-{tag}-seed12-e80-spell-hash.json",
                "hash34": outbox / f"n0-answer-persistent-{tag}-seed34-e80-spell-hash.json",
                "holdout5": outbox / f"n0-holdout-wording-{tag}-5seed.json",
                "surprise5": outbox / f"n0-phase2-surprise-probe-{tag}-5seed.json",
            }.items()
            if v.is_file()
        },
    }
    dest = outbox / f"n0-g3-evidence-rollup-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root)), "sources": len(payload["sources"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
