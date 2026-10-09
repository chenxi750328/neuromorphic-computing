"""只读：训练 outbox 三数 vs 看板 20 考句旁路（定义不同，不当同一门）。"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path


def _load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _train_seeds(tag: str, outbox: Path, arm: str) -> list[dict]:
    tail = "-hash" if arm == "hash" else ""
    out: list[dict] = []
    for part in ("seed0", "seed12", "seed34"):
        blob = _load(outbox / f"n0-answer-persistent-{tag}-{part}-e80-spell{tail}.json")
        if not blob:
            continue
        if blob.get("seeds"):
            for s in blob["seeds"]:
                out.append(
                    {
                        "seed": s.get("seed"),
                        "exam_first": s.get("exam_first"),
                        "exam_second": s.get("exam_second"),
                        "retest_first": s.get("retest_first"),
                        "FAST-LIVE": s.get("FAST-LIVE"),
                    }
                )
        else:
            out.append(
                {
                    "seed": (blob.get("knobs") or {}).get("seed"),
                    "exam_first": blob.get("exam_first"),
                    "exam_second": blob.get("exam_second"),
                    "retest_first": blob.get("retest_first"),
                    "FAST-LIVE": blob.get("FAST-LIVE"),
                }
            )
    return out


def build_payload(tag: str, root: Path) -> dict:
    outbox = root / "chendong/data/outbox"
    hash_board = _load(outbox / f"n0-board-exam-probe-{tag}-hash-5seed.json")
    char_board = _load(outbox / f"n0-board-exam-probe-{tag}-char-5seed.json")
    return {
        "schema": "n0-board-train-exam-reconcile-v0",
        "official_gate": False,
        "note": "训练路径为脉冲/类门三数；看板旁路为写字整串相等。数值不可直接比过门。",
        "train_hash_cross_process": _train_seeds(tag, outbox, "hash"),
        "train_char_cross_process": _train_seeds(tag, outbox, "char"),
        "board_hash_5seed_mean_exam": None if not hash_board else hash_board.get("mean_exam_exact"),
        "board_char_5seed_mean_exam": None if not char_board else char_board.get("mean_exam_exact"),
        "board_hash_5seed_mean_second10": None if not hash_board else hash_board.get("mean_second10_exam_rate"),
        "board_char_5seed_mean_second10": None if not char_board else char_board.get("mean_second10_exam_rate"),
        "train_hash_mean_exam_second": _mean_field(_train_seeds(tag, outbox, "hash"), "exam_second"),
        "train_char_mean_exam_second": _mean_field(_train_seeds(tag, outbox, "char"), "exam_second"),
    }


def _mean_field(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    tag = date.today().strftime("%Y%m%d")
    payload = build_payload(tag, root)
    dest = root / "chendong/data/outbox" / f"n0-board-train-exam-reconcile-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
