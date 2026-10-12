"""字向量 N0 跨进程接着训：第二次必须载入第一次的权重，不是重开。"""
from __future__ import annotations

import sys
import tempfile
from datetime import date
from pathlib import Path

from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_embed_persistent_teach import (
    embed_acc_dest,
    run_acc_only,
    run_ewc_phase,
    run_one_process,
)


def test_embed_acc_dest_follows_evidence_tag_not_calendar() -> None:
    root = Path(__file__).resolve().parents[2]
    tag = resolve_g3_evidence_tag(root)
    dest = embed_acc_dest(root / "chendong/data/outbox", tag, "ewc")
    assert dest.name == f"n0-embed-acc-{tag}-ewc.json"
    calendar = date.today().strftime("%Y%m%d")
    if calendar != tag:
        assert calendar not in dest.name
    src = (Path(__file__).resolve().parent / "chendong_n0_embed_persistent_teach.py").read_text(
        encoding="utf-8"
    )
    assert "resolve_g3_evidence_tag" in src
    assert 'strftime("%Y%m%d")' not in src


def test_acc_only_does_not_change_digest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "n0-embed-acc.pt"
        run_one_process(ckpt, epochs=1)
        d0 = run_acc_only(ckpt)["weight_digest"]
        d1 = run_acc_only(ckpt)["weight_digest"]
        assert d0 == d1


def test_first_then_second_continues() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "n0-embed-test.pt"
        r1 = run_one_process(ckpt, epochs=1)
        assert r1["is_first_ever_process"] is True
        assert r1["step_after"] == r1["n_facts"]
        assert ckpt.is_file()
        r2 = run_one_process(ckpt, epochs=1)
        assert r2["is_first_ever_process"] is False
        assert r2["step_before"] == r1["step_after"]
        assert r2["weight_digest_before"] == r1["weight_digest_after"]
        assert r2["step_after"] > r2["step_before"]


def test_three_calls_accumulate() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "n0-embed-test3.pt"
        steps = [run_one_process(ckpt, epochs=1)["step_after"] for _ in range(3)]
        assert steps == sorted(steps)
        assert len(set(steps)) == 3


def test_ewc_phase1_then_phase2_no_replay() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "n0-embed-ewc.pt"
        p1 = run_ewc_phase(ckpt, epochs=1)
        assert p1["phase"] == 1
        assert p1["trained_label_lo"] == 0
        assert p1["trained_label_hi"] == 9
        assert p1["replayed_first_ten"] is False
        assert ckpt.is_file()
        p2 = run_ewc_phase(ckpt, epochs=1)
        assert p2["phase"] == 2
        assert p2["is_first_ever_process"] is False
        assert p2["step_before"] == p1["step_after"]
        assert p2["weight_digest_before"] == p1["weight_digest_after"]
        assert p2["trained_label_lo"] == 10
        assert p2["trained_label_hi"] == 19
        assert p2["replayed_first_ten"] is False
        assert p2["fc2_old_rows_digest_before"] == p2["fc2_old_rows_digest_after"]
        assert "exam_second" in p2
        assert "retest_first" in p2


def test_ewc_eight_epochs_exam_second_not_collapsed() -> None:
    """官方一进程 seed0 ②=0.4。拆进程若丢掉 Adam，②会塌到 0.1。不调 λ。"""
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "n0-embed-ewc8.pt"
        p1 = run_ewc_phase(ckpt, epochs=8)
        assert p1["exam_first"] >= 0.7
        p2 = run_ewc_phase(ckpt, epochs=8)
        assert p2["exam_second"] >= 0.3
        assert p2["retest_first"] > 0.4
        assert p2["fc2_old_rows_digest_before"] == p2["fc2_old_rows_digest_after"]
        assert p2["replayed_first_ten"] is False


def test_ewc_phase2_already_done_does_not_retrain() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "n0-embed-ewc-done.pt"
        run_ewc_phase(ckpt, epochs=1)
        p2 = run_ewc_phase(ckpt, epochs=1)
        p3 = run_ewc_phase(ckpt, epochs=1)
        assert p3["phase"] == 2
        assert p3["already_done"] is True
        assert p3["weight_digest_before"] == p2["weight_digest_after"]
        assert p3["weight_changed_this_process"] is False


def test_ewc_five_seeds_old_rows_frozen_and_no_collapse() -> None:
    """5 种子加固：旧行冻结逐值生效、旧行保持不塌、新行不塌到随机基线。

    官方门是单种子 seed0（retest=0.7/exam_second=0.4 属高位）。此处锁 5 种子
    的下界：frozen 逐种子成立、retest_first≥0.5、exam_second≥0.2（防塌到 0.1）。
    """
    with tempfile.TemporaryDirectory() as tmp:
        retest, second = [], []
        for s in range(5):
            ckpt = Path(tmp) / f"n0-embed-ewc-{s}.pt"
            p1 = run_ewc_phase(ckpt, epochs=8, seed=s)
            assert p1["phase"] == 1
            p2 = run_ewc_phase(ckpt, epochs=8, seed=s)
            assert p2["phase"] == 2
            assert p2["fc2_old_rows_digest_before"] == p2["fc2_old_rows_digest_after"], f"seed{s} 旧行没冻住"
            assert p2["replayed_first_ten"] is False
            retest.append(p2["retest_first"])
            second.append(p2["exam_second"])
        assert min(retest) >= 0.5, f"旧行保持塌了：{retest}"
        assert min(second) >= 0.2, f"新行塌到随机基线：{second}"


def main() -> int:
    test_first_then_second_continues()
    test_three_calls_accumulate()
    test_ewc_phase1_then_phase2_no_replay()
    test_ewc_eight_epochs_exam_second_not_collapsed()
    test_ewc_phase2_already_done_does_not_retrain()
    test_ewc_five_seeds_old_rows_frozen_and_no_collapse()
    print("PASS test_chendong_n0_embed_persistent_teach")
    return 0


if __name__ == "__main__":
    sys.exit(main())
