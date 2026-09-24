#!/usr/bin/env python3
"""N0 字表：从 teach 20 句建单字表 + df。取代哈希桶，唯一进网映射。

真源：docs/ops/N0架构与训练_高级模型设计_V0.md 一 · 二。
- 词单位：单字（UTF-8 码点逐字）。不收二字、不收三字。
- 表上限 512 行。第 0 行固定 <unk>，零向量，不训练。
- 第 1 行起，按 teach 语料首次出现顺序建行，出现一次建一行。
- 超过 512 行直接报错退出，不静默截断。
- df_c：teach 20 句中含字 c 的句数，建表时算一次，随表冻结。
- 可重跑且结果一致（同输入 → 同表）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from _paths import CHD_ROOT

MAX_ROWS = 512
UNK = "<unk>"
VOCAB_PATH = CHD_ROOT / "config/n0-vocab.json"
FACTS = CHD_ROOT / "data/exam-facts-v0.jsonl"


class VocabOverflow(RuntimeError):
    """建表结果超过 MAX_ROWS，禁止静默截断。"""


@dataclass(frozen=True)
class Vocab:
    char_to_id: dict[str, int]  # 含 <unk> -> 0
    df: dict[str, int]  # 字 -> 含该字的 teach 句数（不含 <unk>）
    n_sentences: int
    built_at: str

    @property
    def size(self) -> int:
        return len(self.char_to_id)

    def id_of(self, ch: str) -> int:
        return self.char_to_id.get(ch, 0)

    def idf(self, ch: str) -> float:
        import math

        d = self.df.get(ch)
        if not d:
            return 0.0
        return math.log(1.0 + self.n_sentences / d)

    def to_json(self) -> dict:
        return {
            "schema": "n0-vocab-v0",
            "max_rows": MAX_ROWS,
            "size": self.size,
            "n_sentences": self.n_sentences,
            "built_at": self.built_at,
            "char_to_id": self.char_to_id,
            "df": self.df,
            "note": "第0行<unk>零向量不训练。df/idf 建表时冻结。取代哈希桶，是 N0 唯一进网映射。",
        }

    @classmethod
    def from_json(cls, blob: dict) -> "Vocab":
        return cls(
            char_to_id=dict(blob["char_to_id"]),
            df=dict(blob["df"]),
            n_sentences=int(blob["n_sentences"]),
            built_at=str(blob["built_at"]),
        )


def _load_teach_sentences(facts_path: Path = FACTS) -> list[str]:
    rows = [json.loads(ln) for ln in facts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [r["teach"] for r in rows]


def build_vocab(sentences: list[str] | None = None) -> Vocab:
    """按首次出现顺序建表；df 按句子集合统计。确定性：同输入同表。"""
    if sentences is None:
        sentences = _load_teach_sentences()

    char_to_id: dict[str, int] = {UNK: 0}
    df: dict[str, int] = {}
    next_id = 1
    for sent in sentences:
        seen_in_sent: set[str] = set()
        for ch in sent:
            if ch not in char_to_id:
                char_to_id[ch] = next_id
                next_id += 1
            if ch not in seen_in_sent:
                df[ch] = df.get(ch, 0) + 1
                seen_in_sent.add(ch)

    if len(char_to_id) > MAX_ROWS:
        raise VocabOverflow(
            f"字表 {len(char_to_id)} 行超过上限 {MAX_ROWS}，禁止静默截断；"
            "请裁示是否扩表或裁剪语料。"
        )

    return Vocab(
        char_to_id=char_to_id,
        df=df,
        n_sentences=len(sentences),
        built_at=datetime.now(timezone.utc).astimezone().isoformat(),
    )


def save_vocab(vocab: Vocab, dest: Path = VOCAB_PATH) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(vocab.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def load_vocab(src: Path = VOCAB_PATH) -> Vocab:
    return Vocab.from_json(json.loads(src.read_text(encoding="utf-8")))


def main() -> int:
    vocab = build_vocab()
    dest = save_vocab(vocab)
    print(json.dumps({"out": str(dest), "size": vocab.size, "n_sentences": vocab.n_sentences}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
