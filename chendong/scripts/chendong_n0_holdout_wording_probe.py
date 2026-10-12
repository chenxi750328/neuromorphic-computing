"""只读：配对考句之外的第三种说法，以及共享字、答案不同的句子。

不教学、不改 exam-facts-v0.jsonl、不写权重。看板那份字表盘上，
对比损失已经见过每条事实的考句。这里的第三种说法不在教句里，也不在考句里。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_board_ask import SPELL_CKPT, _net, ask

# 同一事实、没进过教句/考句的第三种说法。标准答案仍是卷上那条。
THIRDS = [
    ("f00", "水烧开是多少摄氏度"),
    ("f01", "地球绕太阳转一圈要多少天"),
    ("f02", "光每秒大约跑多少公里"),
    ("f03", "人不发烧时体温大概多少度"),
    ("f04", "一年包含多少个月"),
    ("f05", "四条边都相等的方形有几条边"),
    ("f06", "氧分子的式子怎么写"),
    ("f07", "中国首都叫什么"),
    ("f08", "一周一共几天"),
    ("f09", "水的分子式怎么写"),
    ("f10", "三角形内角一共多少度"),
    ("f11", "声音在空气里每秒大约多少米"),
    ("f12", "水结冰是几度"),
    ("f13", "太阳周围有几颗行星"),
    ("f14", "汉字一有几笔"),
    ("f15", "圆的周长除以直径大约是多少"),
    ("f16", "一小时含多少分钟"),
    ("f17", "大人嘴里恒牙通常几颗"),
    ("f18", "空气里最多的气体叫什么"),
    ("f19", "世界最大的洋叫什么"),
]

# 和「月」共享字，算术答案不在那一条「12」上。不当卷上对错。
COMPOSE = [
    ("半年几个月", "6"),
    ("24个月几年", "2"),
    ("两年几个月", "24"),
]


def _spike(stage1, text: str, device) -> torch.Tensor:
    v = stage1.forward_from_text(text, device).squeeze(0)
    return F.normalize(v, dim=0)


def _nearest(stage1, rows, text: str, device) -> tuple[dict, float, dict]:
    q = _spike(stage1, text, device)
    best = None
    best_cos = -2.0
    by_id = {}
    for row in rows:
        cos = float(torch.dot(q, _spike(stage1, row["teach"], device)))
        by_id[row["id"]] = cos
        if cos > best_cos:
            best_cos = cos
            best = row
    return best, best_cos, by_id


def spell_ckpt(seed: int) -> str:
    return f"n0-answer-spell-20261002-seed{seed}-e80-prev-w-ctr0.5-ctrspk-ctr2.pt"


def hash_ckpt(seed: int, tag: str | None = None) -> str:
    tag = tag or resolve_g3_evidence_tag()
    return f"n0-answer-persistent-{tag}-seed{seed}-e80-spell-hash.pt"


def char_xprocess_ckpt(seed: int, tag: str | None = None) -> str:
    tag = tag or resolve_g3_evidence_tag()
    return f"n0-answer-persistent-{tag}-seed{seed}-e80-spell.pt"


def ckpt_for(seed: int, arm: str = "char", tag: str | None = None) -> str:
    tag = tag or resolve_g3_evidence_tag()
    if arm == "hash":
        return hash_ckpt(seed, tag=tag)
    if arm in ("char_xp", "char_xprocess"):
        return char_xprocess_ckpt(seed, tag=tag)
    return spell_ckpt(seed)


def holdout_outbox(root: Path, tag: str, *, five_seed: bool = False, suffix: str = "") -> Path:
    """落点跟证据日 tag；与 rollup / holdout_compare 读的文件名对齐。"""
    name = f"n0-holdout-wording-{tag}-5seed{suffix}.json" if five_seed else f"n0-holdout-wording-{tag}.json"
    return root / "chendong/data/outbox" / name


def probe(seed: int, ckpt: str) -> dict:
    net = _net(seed, ckpt)
    if net["ckpt"] != ckpt:
        raise SystemExit(f"checkpoint missing, fell back to {net['ckpt']}")
    rows = net["rows"]
    by_id = {r["id"]: r for r in rows}
    seen = {(r["teach"], r["exam"]) for r in rows}
    flat = {s for pair in seen for s in pair}
    for fid, text in THIRDS:
        if text in flat:
            raise SystemExit(f"third collides with sheet: {text}")
        if fid not in by_id:
            raise SystemExit(f"unknown fact {fid}")
    device = torch.device("cpu")
    stage1 = net["stage1"]
    items = []

    paired_hit = 0
    for row in rows:
        got = ask(row["exam"], seed=seed, ckpt=ckpt)
        nn, nn_cos, cos_map = _nearest(stage1, rows, row["exam"], device)
        hit = got["answer"] == row["answer"]
        paired_hit += int(hit)
        items.append({
            "kind": "paired_exam",
            "fact_id": row["id"],
            "text": row["exam"],
            "gold": row["answer"],
            "spelled": got["answer"],
            "sheet_hit": hit,
            "nn_fact_id": nn["id"],
            "nn_cos": round(nn_cos, 4),
            "own_cos": round(cos_map[row["id"]], 4),
            "retrieved_own": nn["id"] == row["id"],
            "k_stop": got["k_stop"],
            "stop_reason": got["stop_reason"],
        })

    third_hit = 0
    third_retrieved = 0
    for fid, text in THIRDS:
        row = by_id[fid]
        got = ask(text, seed=seed, ckpt=ckpt)
        nn, nn_cos, cos_map = _nearest(stage1, rows, text, device)
        hit = got["answer"] == row["answer"]
        third_hit += int(hit)
        third_retrieved += int(nn["id"] == fid)
        items.append({
            "kind": "third",
            "fact_id": fid,
            "text": text,
            "gold": row["answer"],
            "spelled": got["answer"],
            "sheet_hit": hit,
            "nn_fact_id": nn["id"],
            "nn_cos": round(nn_cos, 4),
            "own_cos": round(cos_map[fid], 4),
            "retrieved_own": nn["id"] == fid,
            "k_stop": got["k_stop"],
            "stop_reason": got["stop_reason"],
        })

    for text, world in COMPOSE:
        got = ask(text, seed=seed, ckpt=ckpt)
        nn, nn_cos, _cos_map = _nearest(stage1, rows, text, device)
        items.append({
            "kind": "compose",
            "fact_id": None,
            "text": text,
            "world_answer": world,
            "spelled": got["answer"],
            "world_hit": got["answer"] == world,
            "nn_fact_id": nn["id"],
            "nn_answer": nn["answer"],
            "nn_cos": round(nn_cos, 4),
            "k_stop": got["k_stop"],
            "stop_reason": got["stop_reason"],
        })

    paired_retrieved = sum(int(it["retrieved_own"]) for it in items if it["kind"] == "paired_exam")
    return {
        "seed": seed,
        "checkpoint": ckpt,
        "paired_exam_hit": paired_hit,
        "paired_retrieved_own": paired_retrieved,
        "third_sheet_hit": third_hit,
        "third_retrieved_own": third_retrieved,
        "compose_world_hit": sum(int(it["world_hit"]) for it in items if it["kind"] == "compose"),
        "items": items,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    tag = (os.environ.get("N0_CKPT_TAG") or resolve_g3_evidence_tag(root)).strip()
    raw = os.environ.get("N0_SEEDS")
    if not raw:
        result = probe(2, SPELL_CKPT)
        payload = {
            "schema": f"n0-holdout-wording-{tag}",
            "official_gate": False,
            "has_neural_substrate": False,
            "teach": False,
            "checkpoint": SPELL_CKPT,
            "note": "只读看板字表盘。配对考句进过对比损失。第三种说法和算术句没进过。不改考卷、不存权重。推进面。",
            "paired_exam_hit": f"{result['paired_exam_hit']}/20",
            "third_sheet_hit": f"{result['third_sheet_hit']}/20",
            "third_retrieved_own": f"{result['third_retrieved_own']}/20",
            "items": result["items"],
        }
        out = holdout_outbox(root, tag)
    else:
        arm = (os.environ.get("N0_ARM") or "char").strip().lower()
        seeds = [int(s) for s in raw.split(",") if s.strip()]
        results = [probe(seed, ckpt_for(seed, arm=arm, tag=tag)) for seed in seeds]
        n = len(results)
        arm_note = {
            "char": "只读已批写字旋钮字表盘（10-02 单进程门形）",
            "char_xp": f"只读已批写字旋钮字表跨进程盘（tag={tag}）",
            "char_xprocess": f"只读已批写字旋钮字表跨进程盘（tag={tag}）",
            "hash": f"只读已批写字旋钮哈希臂跨进程盘（tag={tag}）",
        }.get(arm, f"arm={arm}")
        suffix = {"hash": "-hash", "char_xp": "-char-xp", "char_xprocess": "-char-xp"}.get(arm, "")
        payload = {
            "schema": f"n0-holdout-wording-{tag}-5seed{suffix}",
            "official_gate": False,
            "has_neural_substrate": False,
            "teach": False,
            "arm": arm,
            "ckpt_tag": tag,
            "note": (
                f"{arm_note}，按种子各问一遍。配对考句进过对比损失。"
                "第三种说法和算术句没进过。不改考卷、不存权重。推进面。"
            ),
            "seeds": seeds,
            "mean": {
                key: round(sum(r[key] for r in results) / n, 2)
                for key in (
                    "paired_exam_hit", "paired_retrieved_own",
                    "third_sheet_hit", "third_retrieved_own", "compose_world_hit",
                )
            },
            "per_seed": results,
        }
        out = holdout_outbox(root, tag, five_seed=True, suffix=suffix)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = payload.get("mean") or {
        k: payload[k] for k in ("paired_exam_hit", "third_sheet_hit", "third_retrieved_own")
    }
    print(json.dumps({"summary": summary, "out": str(out.relative_to(root))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
