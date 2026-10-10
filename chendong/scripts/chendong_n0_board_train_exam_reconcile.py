"""只读：训练 outbox 三数 vs 看板 20 考句旁路（定义不同，不当同一门）。"""
from __future__ import annotations

import json
from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag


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


def _seed0_train_row(rows: list[dict]) -> dict | None:
    for r in rows:
        if r.get("seed") == 0:
            return r
    return rows[0] if len(rows) == 1 else None


def _train_seed_row(rows: list[dict], seed: int) -> dict | None:
    for r in rows:
        if r.get("seed") == seed:
            return r
    return None


def _board_probe_for_seed(outbox: Path, tag: str, seed: int, arm: str) -> dict | None:
    tail = "-hash" if arm == "hash" else ""
    slug = f"n0-answer-persistent-{tag}-seed{seed}-e80-spell{tail}"
    return _load(outbox / f"n0-board-exam-probe-{tag}-{slug}.json")


def _seeds_train_vs_board(
    tag: str,
    outbox: Path,
    arm: str,
    seeds: tuple[int, ...],
) -> list[dict]:
    train_rows = _train_seeds(tag, outbox, arm)
    rows: list[dict] = []
    for s in seeds:
        tr = _train_seed_row(train_rows, s)
        board = _board_probe_for_seed(outbox, tag, s, arm)
        rows.append(
            {
                "seed": s,
                "train_exam_second": None if not tr else tr.get("exam_second"),
                "train_retest_first": None if not tr else tr.get("retest_first"),
                "train_FAST-LIVE": None if not tr else tr.get("FAST-LIVE"),
                "board_exam_hits": None if not board else board.get("exam_hits"),
                "board_exam_exact": None if not board else board.get("exam_exact"),
                "board_exam_split": None if not board else board.get("exam_split"),
                "board_load_meta": None if not board else board.get("load_meta"),
            }
        )
    return rows


def build_payload(tag: str, root: Path) -> dict:
    outbox = root / "chendong/data/outbox"
    hash_board = _load(outbox / f"n0-board-exam-probe-{tag}-hash-5seed.json")
    char_board = _load(outbox / f"n0-board-exam-probe-{tag}-char-5seed.json")
    hash_seed0_board = _load(
        outbox / f"n0-board-exam-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell-hash.json"
    )
    char_seed0_board = _load(
        outbox / f"n0-board-exam-probe-{tag}-n0-answer-persistent-{tag}-seed0-e80-spell.json"
    )
    train_hash = _train_seeds(tag, outbox, "hash")
    train_char = _train_seeds(tag, outbox, "char")
    h0_train = _seed0_train_row(train_hash)
    c0_train = _seed0_train_row(train_char)
    return {
        "schema": "n0-board-train-exam-reconcile-v0",
        "official_gate": False,
        "note": (
            "训练路径为脉冲/类门三数；看板旁路为写字整串相等。数值不可直接比过门。"
            "哈希 seed0 看板若用阶段一盘，须内存 phase2 hydration（见 load_meta）。"
        ),
        "train_hash_cross_process": train_hash,
        "train_char_cross_process": train_char,
        "board_hash_5seed_mean_exam": None if not hash_board else hash_board.get("mean_exam_exact"),
        "board_char_5seed_mean_exam": None if not char_board else char_board.get("mean_exam_exact"),
        "board_hash_5seed_mean_second10": None if not hash_board else hash_board.get("mean_second10_exam_rate"),
        "board_char_5seed_mean_second10": None if not char_board else char_board.get("mean_second10_exam_rate"),
        "train_hash_mean_exam_second": _mean_field(train_hash, "exam_second"),
        "train_char_mean_exam_second": _mean_field(train_char, "exam_second"),
        "hash_seed0_train_vs_board": {
            "train_exam_second": None if not h0_train else h0_train.get("exam_second"),
            "board_exam_hits": None if not hash_seed0_board else hash_seed0_board.get("exam_hits"),
            "board_exam_split": None if not hash_seed0_board else hash_seed0_board.get("exam_split"),
            "board_load_meta": None if not hash_seed0_board else hash_seed0_board.get("load_meta"),
        },
        "char_seed0_train_vs_board": {
            "train_exam_second": None if not c0_train else c0_train.get("exam_second"),
            "board_exam_hits": None if not char_seed0_board else char_seed0_board.get("exam_hits"),
            "board_exam_split": None if not char_seed0_board else char_seed0_board.get("exam_split"),
            "board_load_meta": None if not char_seed0_board else char_seed0_board.get("load_meta"),
        },
        "hash_seed12_train_vs_board": _seeds_train_vs_board(tag, outbox, "hash", (1, 2)),
        "char_seed12_train_vs_board": _seeds_train_vs_board(tag, outbox, "char", (1, 2)),
        "hash_seed34_train_vs_board": _seeds_train_vs_board(tag, outbox, "hash", (3, 4)),
        "char_seed34_train_vs_board": _seeds_train_vs_board(tag, outbox, "char", (3, 4)),
    }


def _mean_field(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    tag = resolve_g3_evidence_tag(root)
    payload = build_payload(tag, root)
    dest = root / "chendong/data/outbox" / f"n0-board-train-exam-reconcile-{tag}.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest.relative_to(root))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
