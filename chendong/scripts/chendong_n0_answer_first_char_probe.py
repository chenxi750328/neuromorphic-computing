"""换问法首字为什么错：看第 0 拍广播离哪条事实的教句最近。

写字网在教句上 17/20，换问法只有 4/20，错的多半在首字。这个探针把每条考卷
问法的第 0 拍广播，跟 20 条教句的第 0 拍广播逐一比余弦，并列出答案突触在这一拍
的前三字。用来判断：首字错是因为广播没把事实分开，还是突触自己塌到高频字。
"""
from __future__ import annotations

import os

import torch

from _paths import DATA
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import _fresh_same_arch
from s5_answer import AnswerReadout
from s5_arch_blackboard import Blackboard
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif
from s5_vocab import build_vocab

CKPT = os.environ.get("NEURO_ANSWER_CKPT", "n0-answer-spell-20261002-seed0-e80-prev-w.pt")


def _load():
    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    st = torch.load(DATA / "body" / CKPT, map_location="cpu", weights_only=False)
    s1, b6, b10, b14, b15, *_ = _fresh_same_arch(0, vocab, "char")
    s1.load_state_dict(st["stage1"])
    s1.idf_pow = float(st.get("idf_pow", 1.0))
    b6.load_state_dict(st["b6"])
    b10.load_state_dict(st["b10"])
    b14.load_state_dict(st["b14"])
    b15.load_state_dict(st["b15"])
    head = AnswerReadout(st["symbols"], extra_dim=int(st.get("extra_dim", 0)))
    head.load_state_dict(st["answer_head"])
    return rows, s1, b6, b10, b14, b15, head


def probe() -> list[dict]:
    rows, s1, b6, b10, b14, b15, head = _load()
    dev = torch.device("cpu")

    def run(text: str) -> dict:
        v = s1._b1a_b2a_b3(text, dev)
        with torch.no_grad():
            return run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
                y=None, teach=False, k_loop=6, answer_head=head,
            )

    teach_r0 = {r["id"]: run(r["teach"])["tick_r64"][0] for r in rows}
    out: list[dict] = []
    for r in rows:
        o = run(r["exam"])
        r0 = o["tick_r64"][0].flatten()
        logits = head.scores(o["tick_r64"][0], 0, None).detach().flatten()
        top = torch.topk(logits, 3)
        sims = {
            k: float(torch.nn.functional.cosine_similarity(r0, t.flatten(), dim=0))
            for k, t in teach_r0.items()
        }
        nearest = sorted(sims.items(), key=lambda kv: -kv[1])[:2]
        out.append({
            "id": r["id"],
            "answer": str(r["answer"]),
            "exam_text": o["answer_text"],
            "hit": o["answer_text"] == str(r["answer"]),
            "first_char_ok": bool(o["answer_text"][:1] == str(r["answer"])[:1]),
            "top3": [head.symbols[int(i)] for i in top.indices],
            "nearest_teach": nearest[0][0],
            "nearest_cos": nearest[0][1],
            "self_cos": sims[r["id"]],
        })
    return out


def main() -> int:
    import json

    rows = probe()
    first_ok = sum(r["first_char_ok"] for r in rows)
    fmt = "{:5}{:8}{:8}{:5} | {:12} | 最近教句 {:5}({:.2f}) 自己({:.2f})"
    print("id   gold    exam     首字 | t0 top3      | 最近教句 cos  自己 cos")
    for r in rows:
        print(fmt.format(
            r["id"], r["answer"], r["exam_text"], "H" if r["first_char_ok"] else ".",
            "".join(r["top3"]), r["nearest_teach"], r["nearest_cos"], r["self_cos"],
        ))
    print(f"首字对 {first_ok}/{len(rows)}")
    out = DATA / "outbox" / f"n0-answer-first-char-probe-{CKPT.removesuffix('.pt')}.json"
    out.write_text(
        json.dumps({"schema": "n0-answer-first-char-probe-v0", "checkpoint": CKPT,
                    "first_char_ok": first_ok, "n": len(rows), "rows": rows},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
