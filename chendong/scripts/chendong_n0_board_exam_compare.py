"""只读：合并两份 board exam probe，标出考句整串不一致的 fact_id。"""
from __future__ import annotations

import json
from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag


def _exam_split(exam_rows: list[dict]) -> dict:
    first = [r for r in exam_rows if int(r.get("label", -1)) < 10]
    second = [r for r in exam_rows if int(r.get("label", -1)) >= 10]
    fh = sum(1 for r in first if r.get("exact"))
    sh = sum(1 for r in second if r.get("exact"))
    return {
        "first10_hits": fh,
        "second10_hits": sh,
        "first10_rate": round(fh / 10, 3) if len(first) == 10 else None,
        "second10_rate": round(sh / 10, 3) if len(second) == 10 else None,
    }


def build_compare(char_blob: dict, hash_blob: dict) -> dict:
    char_by = {r["fact_id"]: r for r in char_blob.get("exam_rows") or []}
    hash_by = {r["fact_id"]: r for r in hash_blob.get("exam_rows") or []}
    fids = sorted(set(char_by) | set(hash_by))
    char_only = []
    hash_only = []
    both_wrong = []
    both_miss_detail: list[dict] = []

    def _row_detail(fid: str) -> dict:
        c = char_by.get(fid, {})
        h = hash_by.get(fid, {})
        return {
            "fact_id": fid,
            "gold": c.get("gold") or h.get("gold"),
            "char_spelled": c.get("spelled"),
            "hash_spelled": h.get("spelled"),
        }

    for fid in fids:
        ce = char_by.get(fid, {}).get("exact")
        he = hash_by.get(fid, {}).get("exact")
        if ce and not he:
            char_only.append(fid)
        elif he and not ce:
            hash_only.append(fid)
        elif ce is False and he is False:
            both_wrong.append(fid)
            both_miss_detail.append(_row_detail(fid))
    return {
        "schema": "n0-board-exam-compare-v0",
        "official_gate": False,
        "char_exam_exact": char_blob.get("exam_exact"),
        "hash_exam_exact": hash_blob.get("exam_exact"),
        "char_only_hits": char_only,
        "hash_only_hits": hash_only,
        "both_miss_exam": both_wrong,
        "n_char_only": len(char_only),
        "n_hash_only": len(hash_only),
        "both_miss_detail": both_miss_detail,
        "exam_split_seed0": {
            "char": _exam_split(char_blob.get("exam_rows") or []),
            "hash": _exam_split(hash_blob.get("exam_rows") or []),
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    tag = resolve_g3_evidence_tag(root)
    outbox = root / "chendong/data/outbox"
    char_path = outbox / f"n0-board-exam-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell.json"
    hash_path = outbox / f"n0-board-exam-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell-hash.json"
    if not char_path.is_file() or not hash_path.is_file():
        print(json.dumps({"skip": True, "reason": "missing exam probe json"}, ensure_ascii=False))
        return
    payload = build_compare(
        json.loads(char_path.read_text(encoding="utf-8")),
        json.loads(hash_path.read_text(encoding="utf-8")),
    )
    dest = outbox / f"n0-board-exam-compare-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root)), "n_char_only": payload["n_char_only"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
