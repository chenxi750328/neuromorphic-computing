#!/usr/bin/env python3
"""老师渠动态选择器单测：不依赖真网络（打桩 `_get_json`）。老师≠主体。"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_teacher_route as tr
from _paths import CONFIG

STRATA = "http://127.0.0.1:8080/v1/models"
OLLAMA = "http://127.0.0.1:11434/v1/models"


def _cfg() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def _tmp(cfg: dict) -> Path:
    path = Path(tempfile.mkdtemp(prefix="chendong-teacher-")) / "cfg.json"
    path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return path


def _up(live: dict[str, list[str]]):
    def fake(url: str, timeout: float) -> dict:
        if url not in live:
            raise OSError(f"connection refused: {url}")
        return {"data": [{"id": m} for m in live[url]]}

    return fake


def test_config_is_not_hardcoded_to_one_route() -> None:
    route = _cfg()["teacherRoute"]
    assert isinstance(route.get("order"), list) and len(route["order"]) >= 2
    assert "routes" in route and route["routes"], "老师路必须是表，不是单个写死的 primary"
    assert route["routes"]["strata-qw-flash-next"]["modelAlias"] == "qwen3.8-flash-next-q2_0"
    assert route["routes"]["local-qwen-27b"]["modelAlias"] == "qwen3.8:27b-64k"


def test_prefix_match_accepts_27b_variants() -> None:
    assert tr._model_registered(["qwen3.8:27b-96k"], "qwen3.8:27b-64k", "prefix:qwen3.8:27b")
    assert not tr._model_registered(["llava:13b"], "qwen3.8:27b-64k", "prefix:qwen3.8:27b")
    assert tr._model_registered(["qwen3.8-flash-next-q2_0"], "qwen3.8-flash-next-q2_0", "exact")
    assert not tr._model_registered(["qwen3.8-flash-next-q2_0-x"], "qwen3.8-flash-next-q2_0", "exact")


def test_prefers_first_healthy_in_order() -> None:
    tr._get_json = _up({STRATA: ["qwen3.8-flash-next-q2_0"], OLLAMA: ["qwen3.8:27b-64k"]})
    res = tr.resolve_teacher(config_path=_tmp(_cfg()))
    assert res["chosen"] == "strata-qw-flash-next" and not res["fallback"]


def test_falls_back_to_ollama_when_strata_down() -> None:
    tr._get_json = _up({OLLAMA: ["qwen3.8:27b-96k"]})
    res = tr.resolve_teacher(config_path=_tmp(_cfg()))
    assert res["chosen"] == "local-qwen-27b" and not res["fallback"]


def test_falls_back_to_deepseek_when_both_down() -> None:
    tr._get_json = _up({})
    res = tr.resolve_teacher(config_path=_tmp(_cfg()))
    assert res["fallback"] is True and res["chosen"] == "deepseek-api"
    assert all(not p["ok"] for p in res["probes"])


def test_model_not_registered_counts_as_down() -> None:
    tr._get_json = _up({STRATA: ["some-other-model"], OLLAMA: ["qwen3.8:27b-64k"]})
    res = tr.resolve_teacher(config_path=_tmp(_cfg()))
    assert res["chosen"] == "local-qwen-27b", "模型没注册进去不能算可用"


def test_does_not_touch_substrate_flag() -> None:
    assert _cfg().get("hasNeuralSubstrate") is False


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("PASS test_chendong_teacher_route")
    return 0


if __name__ == "__main__":
    sys.exit(main())
