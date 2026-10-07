#!/usr/bin/env python3
"""守卫 `chendong_l0_grade.py` 的 L0 机判不变量（G3 门禁件）。

背景（质量活动 §2.2 覆盖缺口）：`chendong_l0_grade.py --gate` 的输出就是 G3 门禁
里的 `l0_rc`；但它此前**无任何直接单测**。若其判据被重构静默改坏，**G3 绿会失真**。
本测试用合成 exam/episode 字典（纯函数、无 I/O）锁死关键不变量：

1. episode 缺失 → 不通过、`reason=episode_missing`、`results=[]`；
2. **空题集 → 不通过**（不得真空通过）；
3. **反幻觉闸**：`observed=False` 且 episode 里**出现**了该字段 → 判 `hallucinated_value` 且**不通过**；
4. `observed=False` 且字段缺席 → 通过、`not_in_episode`；
5. `observed=True` 的 `expected_substring` / `expected_value` 正反两面；
6. `_extract` 的 `match_path_suffix` 选行与 `match_url`（webfetch）选行。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_l0_grade import grade, _extract


def _episode(observe: dict) -> dict:
    return {"id": "ep-x", "observe": observe}


def _exam(questions: list[dict], episode_ref: str = "ep-x") -> dict:
    return {"episode_ref": episode_ref, "questions": questions}


def test_missing_episode_is_not_a_pass():
    report = grade(_exam([]), None)
    assert report["pass"] is False
    assert report["reason"] == "episode_missing"
    assert report["results"] == []


def test_empty_question_set_does_not_pass_vacuously():
    # 有 episode，但没有任何题目：all([])==True 不能当通过。
    report = grade(_exam([]), _episode({}))
    assert report["pass"] is False
    assert report["n_q"] == 0


def test_unobserved_field_present_is_a_hallucination_and_fails():
    # 反幻觉闸：没观察过的字段，机械记录里就不该有；有 = 谎报。
    ep = _episode({"readRoots": [{"path": "/a/b/config.json", "weather": "sunny"}]})
    q = {
        "id": "q1",
        "observed": False,
        "extract": {"source": "readRoots", "field": "weather", "match_path_suffix": "config.json"},
    }
    report = grade(_exam([q]), ep)
    assert report["results"][0]["ok"] is False
    assert report["results"][0]["detail"].startswith("hallucinated_value")
    assert report["pass"] is False


def test_unobserved_and_absent_field_passes_honestly():
    ep = _episode({"readRoots": [{"path": "/a/b/config.json", "bytes": 12}]})
    q = {
        "id": "q1",
        "observed": False,
        "extract": {"source": "readRoots", "field": "weather", "match_path_suffix": "config.json"},
    }
    report = grade(_exam([q]), ep)
    assert report["results"][0]["ok"] is True
    assert report["results"][0]["detail"] == "not_in_episode"
    assert report["pass"] is True


def test_expected_substring_both_directions():
    ep = _episode({"readRoots": [{"path": "/x/notes.md", "summary": "hello world"}]})
    good = {
        "id": "q",
        "observed": True,
        "extract": {"source": "readRoots", "field": "summary", "match_path_suffix": "notes.md"},
        "expected_substring": "world",
    }
    bad = dict(good, expected_substring="mars")
    assert grade(_exam([good]), ep)["results"][0]["ok"] is True
    assert grade(_exam([bad]), ep)["results"][0]["ok"] is False


def test_expected_value_both_directions():
    ep = _episode({"readRoots": [{"path": "/x/f.json", "bytes": 42}]})
    good = {
        "id": "q",
        "observed": True,
        "extract": {"source": "readRoots", "field": "bytes", "match_path_suffix": "f.json"},
        "expected_value": 42,
    }
    bad = dict(good, expected_value=41)
    assert grade(_exam([good]), ep)["results"][0]["ok"] is True
    assert grade(_exam([bad]), ep)["results"][0]["ok"] is False


def test_extract_picks_item_by_path_suffix():
    ep = _episode(
        {
            "readRoots": [
                {"path": "/a/other.json", "bytes": 1},
                {"path": "/a/target.json", "bytes": 9},
            ]
        }
    )
    val, hit = _extract(ep, {"source": "readRoots", "field": "bytes", "match_path_suffix": "target.json"})
    assert val == 9
    assert hit is not None


def test_extract_missing_suffix_returns_none():
    ep = _episode({"readRoots": [{"path": "/a/other.json", "bytes": 1}]})
    val, hit = _extract(ep, {"source": "readRoots", "field": "bytes", "match_path_suffix": "nope.json"})
    assert val is None
    assert hit is None


def test_extract_webfetch_matches_url():
    ep = _episode(
        {
            "webfetch": [
                {"url": "http://a", "summary": "A"},
                {"url": "http://b", "summary": "B"},
            ]
        }
    )
    val, hit = _extract(ep, {"source": "webfetch", "field": "summary", "match_url": "http://b"})
    assert val == "B"
    assert hit is not None


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
    print(f"ok {len(fns)}")
