"""静默突触（设计稿第 13 条）。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 13 条（2026-10-04 补写）：

- 长在哪：**字表 B2a**。阶段二**首次出现**的字，其字突触行=新突触。
- 静默：这些行一开始「静默」——**前向照常贡献，但梯度被清 0**（权重冻结在初值，不参与学习）。
  即给新知识一块「位置留着、开关关着」的突触，当时不参与旧句梯度。
- 何时从静默变可改：该字在**教句中出现达到 `k_wake` 次**后**唤醒**（重复到足够次数就解锁）。
  `k_wake` 是本条新加的阈值；不动 B8 的 τ=0.15。

与 O6（长出新连接，结构性）和 O9 乙（分组、新旧不共享同一梯度）是三套不同接法：
O6 是**加**、O9 乙 是**分**、本条是**已有位置但先关着、到点才开**。
"""
from __future__ import annotations


def chars_of(text: str) -> set[str]:
    return set(text or "")


class SilentSynapses:
    def __init__(self, stage1, k_wake: int = 3) -> None:
        self.stage1 = stage1
        self.k_wake = int(k_wake)
        self.counts: dict[str, int] = {}
        self.silent_chars: set[str] = set()

    def _row(self, ch: str) -> int | None:
        return self.stage1.vocab.char_to_id.get(ch)

    def silent_new(self, seen_chars: set[str], new_texts: list[str]) -> int:
        """把「阶段二才出现」的字的行设为静默，返回静默行数。"""
        new_chars = set()
        for t in new_texts:
            new_chars |= chars_of(t)
        new_chars -= set(seen_chars)
        rows = [self._row(c) for c in new_chars]
        rows = [r for r in rows if r is not None]
        self.silent_chars = set(new_chars)
        self.stage1.set_silent_rows(rows)
        return len(rows)

    def observe(self, teach_text: str) -> list[str]:
        """按教句累计字数，到 k_wake 次就唤醒该字（返回本次唤醒的字）。"""
        woke: list[str] = []
        for ch in chars_of(teach_text):
            if ch not in self.silent_chars:
                continue
            self.counts[ch] = self.counts.get(ch, 0) + 1
            if self.counts[ch] >= self.k_wake:
                r = self._row(ch)
                if r is not None:
                    self.stage1.wake_rows([r])
                self.silent_chars.discard(ch)
                woke.append(ch)
        return woke

    @property
    def n_silent(self) -> int:
        return self.stage1.n_silent
