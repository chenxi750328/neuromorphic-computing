"""G4 门改挂 N0：改完权重要比不改好。不用回放过门。不翻基底。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from chendong_g4_n0_gate import judge_n0, _many


def test_update_beats_no_train_on_exam_and_retest() -> None:
    out = judge_n0(
        update={"exam_first": 0.5, "exam_second": 0.0, "retest_first": 0.3},
        no_train={"exam_first": 0.1, "exam_second": 0.0, "retest_first": 0.1},
        weight_changed=True,
    )
    assert out["ok"] is True
    assert out["exam_better"] is True
    assert out["retest_better"] is True
    assert out["weight_changed"] is True
    assert out["has_neural_substrate"] is False
    assert out["object"] == "N0"
    assert out["not_mnist"] is True
    assert out["not_o34"] is True
    assert "replay" not in out


def test_equal_exam_is_not_better() -> None:
    out = judge_n0(
        update={"exam_first": 0.1, "retest_first": 0.2},
        no_train={"exam_first": 0.1, "retest_first": 0.1},
        weight_changed=True,
    )
    assert out["ok"] is False
    assert out["exam_better"] is False


def test_worse_retest_fails() -> None:
    out = judge_n0(
        update={"exam_first": 0.8, "retest_first": 0.0},
        no_train={"exam_first": 0.1, "retest_first": 0.1},
        weight_changed=True,
    )
    assert out["ok"] is False
    assert out["retest_better"] is False


def test_no_weight_change_fails() -> None:
    out = judge_n0(
        update={"exam_first": 0.9, "retest_first": 0.9},
        no_train={"exam_first": 0.1, "retest_first": 0.1},
        weight_changed=False,
    )
    assert out["ok"] is False
    assert out["weight_changed"] is False


def test_replay_cannot_pass_the_gate() -> None:
    out = judge_n0(
        update={"exam_first": 0.1, "retest_first": 0.1},
        no_train={"exam_first": 0.1, "retest_first": 0.1},
        weight_changed=True,
        replay={"retest_first": 0.9},
    )
    assert out["ok"] is False
    assert "replay" not in out


def test_live_exam_json_uses_same_rule() -> None:
    path = Path(__file__).resolve().parents[1] / "data/outbox/exam-facts-latest.json"
    blob = json.loads(path.read_text(encoding="utf-8"))
    arms = blob["arms"]
    out = judge_n0(
        update=arms["update_weights"],
        no_train=arms["no_train"],
        weight_changed=bool(blob.get("weight_changed")),
    )
    assert out["has_neural_substrate"] is False
    assert out["object"] == "N0"
    assert out["exam_better"] is (arms["update_weights"]["exam_first"] > arms["no_train"]["exam_first"])
    no_retest = arms["no_train"].get("retest_first", arms["no_train"]["retest_first_after_second"])
    assert out["retest_better"] is (arms["update_weights"]["retest_first"] > no_retest)


def test_many_requires_all_seeds_pass() -> None:
    """5 种子加固语义：只有逐种子全过，聚合才 ok（不拿均值掩盖单种子塌陷）。"""
    rows = [
        judge_n0(update={"exam_first": 0.7, "retest_first": 0.4},
                 no_train={"exam_first": 0.1, "retest_first": 0.1}, weight_changed=True),
        judge_n0(update={"exam_first": 0.5, "retest_first": 0.6},
                 no_train={"exam_first": 0.1, "retest_first": 0.1}, weight_changed=True),
        judge_n0(update={"exam_first": 0.5, "retest_first": 0.4},
                 no_train={"exam_first": 0.1, "retest_first": 0.1}, weight_changed=True),
    ]
    out = _many(rows)
    assert out["ok"] is True
    assert out["n_ok"] == 3 and out["n_seeds"] == 3
    assert out["exam_gap_min"] > 0.0 and out["retest_gap_min"] > 0.0
    assert out["weight_changed_all"] is True
    assert out["has_neural_substrate"] is False
    assert out["object"] == "N0"


def test_many_flags_single_failing_seed() -> None:
    rows = [
        judge_n0(update={"exam_first": 0.7, "retest_first": 0.4},
                 no_train={"exam_first": 0.1, "retest_first": 0.1}, weight_changed=True),
        judge_n0(update={"exam_first": 0.1, "retest_first": 0.4},
                 no_train={"exam_first": 0.1, "retest_first": 0.1}, weight_changed=True),
    ]
    out = _many(rows)
    assert out["ok"] is False  # 单种子 exam 打平 → 不稳健
    assert out["n_ok"] == 1 and out["n_seeds"] == 2
    assert out["exam_gap_min"] == 0.0


def main() -> int:
    test_update_beats_no_train_on_exam_and_retest()
    test_equal_exam_is_not_better()
    test_worse_retest_fails()
    test_no_weight_change_fails()
    test_replay_cannot_pass_the_gate()
    test_live_exam_json_uses_same_rule()
    test_many_requires_all_seeds_pass()
    test_many_flags_single_failing_seed()
    print("PASS test_g4_n0_gate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
