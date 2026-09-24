"""N0 跨进程接着训：验证第二次调用真的从第一次的权重继续，不是悄悄重开。"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from chendong_n0_persistent_teach import run_one_process


def test_first_call_initializes_and_second_call_continues_not_reinit() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "n0-test.pt"

        r1 = run_one_process(ckpt, epochs=1)
        assert r1["is_first_ever_process"] is True
        assert r1["step_before"] == 0
        assert r1["step_after"] == r1["n_facts"]  # 1 epoch * n_facts
        assert ckpt.is_file(), "第一次调用后必须落盘 checkpoint"

        r2 = run_one_process(ckpt, epochs=1)
        assert r2["is_first_ever_process"] is False, "第二次调用必须识别到已有 checkpoint，不是首次初始化"
        assert r2["step_before"] == r1["step_after"], "第二次调用必须从第一次结束的 step 继续，不是从 0 重开"
        assert r2["weight_digest_before"] == r1["weight_digest_after"], (
            "第二次调用载入的权重必须跟第一次调用结束时保存的权重一致"
            "（跨进程真的接上了，不是重新seed(0)初始化出一份长得不一样的网）"
        )
        assert r2["step_after"] > r2["step_before"], "第二次调用教完 step 必须继续累加"


def test_third_call_keeps_accumulating() -> None:
    """三次独立调用（模拟三个进程），step 应严格单调递增，不回退。"""
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "n0-test3.pt"
        steps = []
        for _ in range(3):
            r = run_one_process(ckpt, epochs=1)
            steps.append(r["step_after"])
        assert steps == sorted(steps), f"跨进程 step 应严格递增，实测 {steps}"
        assert len(set(steps)) == 3, "三次调用的 step 应各不相同（真的在累加，不是原地不动）"


def main() -> int:
    test_first_call_initializes_and_second_call_continues_not_reinit()
    test_third_call_keeps_accumulating()
    print("PASS test_chendong_n0_persistent_teach")
    return 0


if __name__ == "__main__":
    sys.exit(main())
