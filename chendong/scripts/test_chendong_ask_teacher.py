#!/usr/bin/env python3
"""代问老师单测：不依赖真网络（打桩 `tr.resolve_teacher` 与 `at._post_json`）。老师≠主体。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_ask_teacher as at
import chendong_teacher_route as tr

_SAVED: dict = {}


def _patch(obj, name: str, value) -> None:
    """打桩并在测试结束还原——防止污染共享模块（pytest 同进程会串扰）。"""
    _SAVED.setdefault((id(obj), name), (obj, name, getattr(obj, name)))
    setattr(obj, name, value)


def _restore() -> None:
    for obj, name, old in _SAVED.values():
        setattr(obj, name, old)
    _SAVED.clear()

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
    _patch(at, "_resolve", lambda *a, **k: res)


def _stub_ok():
    calls: list[tuple] = []

    def fake(url, payload, timeout, headers=None):
        calls.append((url, payload, timeout, headers))
        return {"choices": [{"message": {"content": "老师答"}}], "usage": {"total_tokens": 3}}

    _patch(at, "_post_json", fake)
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

    _patch(at, "_post_json", boom)
    res = at.ask_teacher("问")
    assert res["ok"] is False and res["reason"] == "no_route"
    assert posted == []


def test_dry_run_does_not_post_or_need_network() -> None:
    _stub_resolve(_HEALTHY)

    def boom(*a, **k):
        raise AssertionError("dry-run 不该发请求")

    _patch(at, "_post_json", boom)
    res = at.ask_teacher("问", dry_run=True)
    assert res["ok"] and res["dry_run"] is True and res["text"] is None


def test_unexpected_response_is_not_ok() -> None:
    _stub_resolve(_HEALTHY)
    _patch(at, "_post_json", lambda *a, **k: {"nope": 1})
    res = at.ask_teacher("问")
    assert res["ok"] is False and res["reason"] == "unexpected_response"


def test_thinking_model_surfaces_reasoning_and_truncation() -> None:
    _stub_resolve(_HEALTHY)
    # 思考模型：max_tokens 全被 reasoning_content 吃光，正文未开始。
    _patch(at, "_post_json", lambda *a, **k: {
        "choices": [{"message": {"content": None, "reasoning_content": "在想…"}, "finish_reason": "length"}]
    })
    res = at.ask_teacher("问", max_tokens=16)
    assert res["ok"] is False and res["reason"] == "truncated_in_reasoning"
    assert res["reasoning"] == "在想…" and res["finish_reason"] == "length"


def test_content_with_reasoning_still_ok() -> None:
    _stub_resolve(_HEALTHY)
    _patch(at, "_post_json", lambda *a, **k: {
        "choices": [{"message": {"content": "收到", "reasoning_content": "想一下"}, "finish_reason": "stop"}]
    })
    res = at.ask_teacher("问")
    assert res["ok"] is True and res["text"] == "收到" and res["reasoning"] == "想一下"


def test_network_error_is_not_ok_not_raise() -> None:
    import urllib.error

    _stub_resolve(_HEALTHY)

    def err(*a, **k):
        raise urllib.error.URLError("connection refused")

    _patch(at, "_post_json", err)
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


def _tmp_paths():
    import tempfile

    d = Path(tempfile.mkdtemp(prefix="chendong-ask-"))
    ask_log = d / "ask-log.jsonl"
    metrics = d / "growth-metrics.json"
    _patch(at, "ASK_LOG", ask_log)
    _patch(at, "METRICS", metrics)
    return ask_log, metrics


def test_default_resolve_delegates_to_teacher_route() -> None:
    calls: list = []

    def fake(cfg, timeout=None):
        calls.append((cfg, timeout))
        return _HEALTHY

    _patch(tr, "resolve_teacher", fake)
    out = at._resolve(None, 1.0)
    assert out is _HEALTHY and calls == [(None, 1.0)]


def _quota_file(used: int = 0, limit: int = 200, date: str | None = None):
    import json
    import tempfile

    d = Path(tempfile.mkdtemp(prefix="chendong-quota-"))
    qf = d / "daily-quota.json"
    qf.write_text(
        json.dumps({"date": date or at._today(), "limits": {"deepseek_flash": limit}, "counts": {"deepseek_flash": used}}),
        encoding="utf-8",
    )
    _patch(at, "QUOTA_FILE", qf)
    return qf


def test_quota_local_engine_not_applied() -> None:
    _quota_file(used=999, limit=1)
    st = at.quota_status("Strata")
    assert st["applies"] is False and st["ok"] is True
    assert at.quota_consume("Ollama")["applies"] is False


def test_quota_deepseek_blocks_at_limit() -> None:
    _quota_file(used=200, limit=200)
    st = at.quota_status("DeepSeek API")
    assert st["applies"] is True and st["ok"] is False and st["limit"] == 200 and st["used"] == 200


def test_quota_rollover_treats_stale_date_as_zero() -> None:
    _quota_file(used=200, limit=200, date="2026-01-01")
    st = at.quota_status("DeepSeek API")
    assert st["ok"] is True and st["used"] == 0, "跨日必须归零，不沿用昨日"


def test_quota_consume_increments_and_persists() -> None:
    import json

    qf = _quota_file(used=5, limit=200)
    at.quota_consume("DeepSeek API")
    at.quota_consume("DeepSeek API")
    data = json.loads(qf.read_text(encoding="utf-8"))
    assert data["counts"]["deepseek_flash"] == 7 and data["date"] == at._today()


def test_ask_blocks_when_quota_exhausted_without_posting() -> None:
    _stub_resolve({"ok": True, "chosen": "deepseek-api", "engine": "DeepSeek API",
                   "baseUrl": "https://api.deepseek.com/v1", "model": "deepseek-chat", "fallback": True})
    _quota_file(used=200, limit=200)
    posted: list = []

    def boom(*a, **k):
        posted.append(a)
        raise AssertionError("配额用尽不该发请求")

    _patch(at, "_post_json", boom)
    res = at.ask_teacher("问")
    assert res["ok"] is False and res["reason"] == "quota_exhausted"
    assert posted == []


def test_record_ask_writes_log_and_bumps_strata() -> None:
    import json

    ask_log, metrics = _tmp_paths()
    metrics.write_text(json.dumps({"ask_ollama_count": 1, "ask_deepseek_count": 8, "ask_human_count": 0}), encoding="utf-8")
    res = {"ok": True, "text": "收到", "text_len": 2, "route": {"engine": "Strata", "chosen": "strata-qw-flash-next", "model": "m", "fallback": False}}
    rec = at.record_ask(res, "只回两个字：收到")
    assert rec["channel"] == "Strata" and rec["text_digest"] == at._digest("收到")
    assert "answer" not in rec, "默认不落老师正文"
    lines = [ln for ln in ask_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1 and json.loads(lines[0])["question"] == "只回两个字：收到"
    m = json.loads(metrics.read_text(encoding="utf-8"))
    assert m["ask_strata_count"] == 1
    assert m["ask_ollama_count"] == 1 and m["ask_deepseek_count"] == 8  # 旧渠计数不动
    assert m["ask_total_count"] == 10  # 1+8+0+1
    assert m["ask_by_engine"] == {"Strata": 1}
    assert m["last_ask_at"]


def test_record_ask_maps_ollama_and_deepseek() -> None:
    import json

    _ask_log, metrics = _tmp_paths()
    at.record_ask({"ok": True, "text": "x", "route": {"engine": "Ollama"}}, "q1")
    at.record_ask({"ok": False, "reason": "no_route", "route": {"engine": "DeepSeek API", "fallback": True}}, "q2")
    m = json.loads(metrics.read_text(encoding="utf-8"))
    assert m["ask_ollama_count"] == 1 and m["ask_deepseek_count"] == 1
    assert m["ask_total_count"] == 2 and m["ask_by_engine"] == {"Ollama": 1, "DeepSeek API": 1}


def test_record_ask_counts_attempts_even_when_failed() -> None:
    import json

    ask_log, _metrics = _tmp_paths()
    at.record_ask({"ok": False, "reason": "ask_failed: x", "route": {"engine": "Strata"}}, "q")
    rec = json.loads(ask_log.read_text(encoding="utf-8").strip())
    assert rec["ok"] is False and rec["reason"] == "ask_failed: x"
    assert rec["text_digest"] is None


def test_record_ask_include_answer_opt_in() -> None:
    _ask_log, _metrics = _tmp_paths()
    rec = at.record_ask({"ok": True, "text": "收到", "route": {"engine": "Strata"}}, "q", include_answer=True)
    assert rec["answer"] == "收到"


def test_record_ask_never_flips_substrate() -> None:
    _ask_log, _metrics = _tmp_paths()
    rec = at.record_ask({"ok": True, "text": "x", "route": {"engine": "Strata"}}, "q", include_answer=True)
    assert rec["has_neural_substrate"] is False and rec["teacher_is_not_emit"] is True



def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            finally:
                _restore()  # 每个测试后还原，杜绝跨测试/跨模块残留
    print("PASS test_chendong_ask_teacher")
    return 0


try:  # pytest 收集时不走 main()，用 autouse fixture 同样每例还原
    import pytest

    @pytest.fixture(autouse=True)
    def _isolate_stubs():
        yield
        _restore()
except ImportError:  # 无 pytest 时退回 main() 的 try/finally
    pass


if __name__ == "__main__":
    sys.exit(main())
