#!/usr/bin/env python3
"""代问老师单测：不依赖真网络（打桩 `tr.resolve_teacher` 与 `at._post_json`）。老师≠主体。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_ask_teacher as at
import chendong_teacher_route as tr

_HEALTHY = {
    "ok": True,
    "chosen": "strata-qw-flash-next",
    "engine": "Strata",
    "baseUrl": "http://127.0.0.1:8080/v1",
    "model": "qwen3.8-flash-next-q2_0",
    "probes": [],
    "fallback": False,
}
_DOWN = {
    "ok": False,
    "chosen": "deepseek-api",
    "engine": "DeepSeek API",
    "baseUrl": None,
    "model": None,
    "probes": [{"name": "strata-qw-flash-next", "ok": False}],
    "fallback": True,
}


def _stub_resolve(res):
    tr.resolve_teacher = lambda *a, **k: res  # type: ignore[assignment]


def _stub_ok():
    calls: list[tuple] = []

    def fake(url, payload, timeout, headers=None):
        calls.append((url, payload, timeout, headers))
        return {"choices": [{"message": {"content": "老师答"}}], "usage": {"total_tokens": 3}}

    at._post_json = fake  # type: ignore[assignment]
    return calls


def test_ask_uses_resolved_route_and_openai_path() -> None:
    _stub_resolve(_HEALTHY)
    calls = _stub_ok()
    res = at.ask_teacher("你好", timeout=5.0)
    assert res["ok"] and res["text"] == "老师答"
    url, payload, _t, _h = calls[0]
    assert url == "http://127.0.0.1:8080/v1/chat/completions", url
    assert payload["model"] == "qwen3.8-flash-next-q2_0"
    assert payload["messages"] == [{"role": "user", "content": "你好"}]
    assert payload["stream"] is False and payload["temperature"] == 0.0


def test_system_prompt_prepended() -> None:
    _stub_resolve(_HEALTHY)
    calls = _stub_ok()
    at.ask_teacher("问", system="你是老师")
    assert calls[0][1]["messages"][0] == {"role": "system", "content": "你是老师"}


def test_max_tokens_passed_through() -> None:
    _stub_resolve(_HEALTHY)
    calls = _stub_ok()
    at.ask_teacher("问", max_tokens=128)
    assert calls[0][1]["max_tokens"] == 128


def test_no_route_does_not_post() -> None:
    _stub_resolve(_DOWN)
    posted: list = []

    def boom(*a, **k):
        posted.append(a)
        raise AssertionError("不该发请求")

    at._post_json = boom  # type: ignore[assignment]
    res = at.ask_teacher("问")
    assert res["ok"] is False and res["reason"] == "no_route"
    assert posted == []


def test_dry_run_does_not_post_or_need_network() -> None:
    _stub_resolve(_HEALTHY)

    def boom(*a, **k):
        raise AssertionError("dry-run 不该发请求")

    at._post_json = boom  # type: ignore[assignment]
    res = at.ask_teacher("问", dry_run=True)
    assert res["ok"] and res["dry_run"] is True and res["text"] is None


def test_unexpected_response_is_not_ok() -> None:
    _stub_resolve(_HEALTHY)
    at._post_json = lambda *a, **k: {"nope": 1}  # type: ignore[assignment]
    res = at.ask_teacher("问")
    assert res["ok"] is False and res["reason"] == "unexpected_response"


def test_thinking_model_surfaces_reasoning_and_truncation() -> None:
    _stub_resolve(_HEALTHY)
    # 思考模型：max_tokens 全被 reasoning_content 吃光，正文未开始。
    at._post_json = lambda *a, **k: {  # type: ignore[assignment]
        "choices": [{"message": {"content": None, "reasoning_content": "在想…"}, "finish_reason": "length"}]
    }
    res = at.ask_teacher("问", max_tokens=16)
    assert res["ok"] is False and res["reason"] == "truncated_in_reasoning"
    assert res["reasoning"] == "在想…" and res["finish_reason"] == "length"


def test_content_with_reasoning_still_ok() -> None:
    _stub_resolve(_HEALTHY)
    at._post_json = lambda *a, **k: {  # type: ignore[assignment]
        "choices": [{"message": {"content": "收到", "reasoning_content": "想一下"}, "finish_reason": "stop"}]
    }
    res = at.ask_teacher("问")
    assert res["ok"] is True and res["text"] == "收到" and res["reasoning"] == "想一下"


def test_network_error_is_not_ok_not_raise() -> None:
    import urllib.error

    _stub_resolve(_HEALTHY)

    def err(*a, **k):
        raise urllib.error.URLError("connection refused")

    at._post_json = err  # type: ignore[assignment]
    res = at.ask_teacher("问")
    assert res["ok"] is False and res["reason"].startswith("ask_failed:")


def test_api_key_bearer_only_when_present() -> None:
    import os

    _stub_resolve(_HEALTHY)
    calls = _stub_ok()
    saved = {k: os.environ.pop(k, None) for k in ("CHENDONG_TEACHER_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY")}
    try:
        at.ask_teacher("问")
        assert "Authorization" not in (calls[0][3] or {})
        os.environ["CHENDONG_TEACHER_API_KEY"] = "sk-test"
        at.ask_teacher("问")
        assert calls[1][3]["Authorization"] == "Bearer sk-test"
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_never_claims_emit_or_substrate() -> None:
    _stub_resolve(_HEALTHY)
    _stub_ok()
    res = at.ask_teacher("问")
    assert res["teacher_is_not_emit"] is True
    assert res["changed_weights"] is False and res["wrote_episode"] is False
    assert res["has_neural_substrate"] is False


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("PASS test_chendong_ask_teacher")
    return 0


if __name__ == "__main__":
    sys.exit(main())
