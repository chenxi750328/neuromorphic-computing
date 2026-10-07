#!/usr/bin/env python3
"""`chendong_observe_m5.py`（SYS-M5 机械观察，无 LLM）直接单测守卫。

该脚本是 SYS-M5 落地件、写 episode 与成长看板 `active_days`，此前**无任何测试文件引用**。
本文件卡死：`_Text`/`_excerpt`/`_now`/`read_root`/`_count_active_days`/`webfetch`
（含失败路径不抛）与 `main()` 落盘语义（**`--if-new-day` 防倒填第 7 日**）。

**安全**：所有调用 `main()` 的用例一律把 `EPISODES/METRICS/OUTBOX/CONFIG` `monkeypatch`
到 `tmp_path`，**绝不触碰仓库真实活跃日历**。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import chendong_observe_m5 as M


# ---------- 纯函数 ----------

def test_excerpt_short_passthrough_collapses_whitespace() -> None:
    assert M._excerpt("  a  b ", 10) == "a b"
    assert M._excerpt("a\n\nb\tc", 20) == "a b c"


def test_excerpt_truncation_length_and_ellipsis() -> None:
    out = M._excerpt("x" * 300, 240)
    assert len(out) == 240
    assert out.endswith("…")
    assert out[:239] == "x" * 239


def test_text_htmlparser_strips_tags_and_joins() -> None:
    p = M._Text()
    p.feed("<p>Hello <b>World</b></p><span>  x </span>")
    assert p.text() == "Hello World x"
    # 全空白 → 空
    q = M._Text()
    q.feed("<p>   </p>")
    assert q.text() == ""


def test_now_is_utc_plus_8() -> None:
    assert M._now().utcoffset().total_seconds() == 8 * 3600
    assert M.TZ.utcoffset(None).total_seconds() == 8 * 3600


def test_read_root_reports_lines_title_bytes(tmp_path: Path) -> None:
    p = tmp_path / "doc.md"
    p.write_text("# 标题 X\n正文一\n正文二\n", encoding="utf-8")
    r = M.read_root(p)
    assert r["ok"] is True
    assert r["tool"] == "read_file"
    assert r["lines"] == 4  # 3 个 \n + 1
    assert r["bytes"] == len(p.read_bytes())
    assert "标题 X" in r["summary"]


def test_read_root_no_heading_gives_blank_title(tmp_path: Path) -> None:
    p = tmp_path / "plain.txt"
    p.write_text("no heading\nalpha\n", encoding="utf-8")
    r = M.read_root(p)
    assert "「」" in r["summary"]


def test_count_active_days_missing_file_returns_empty(tmp_path: Path) -> None:
    assert M._count_active_days(tmp_path / "nope.jsonl") == []


def test_count_active_days_unique_sorted_skips_blank_ts(tmp_path: Path) -> None:
    f = tmp_path / "e.jsonl"
    f.write_text(
        '{"ts":"2026-01-02T10:00:00+08:00"}\n'
        "\n"
        '{"ts":"2026-01-01T00:00:00+08:00"}\n'
        '{"ts":"2026-01-02T23:00:00+08:00"}\n'  # 同日去重
        '{"ts":""}\n'  # 空 ts 不计
        "{}\n",  # 无 ts 键不计
        encoding="utf-8",
    )
    assert M._count_active_days(f) == ["2026-01-01", "2026-01-02"]


# ---------- webfetch（含失败不抛） ----------

def test_webfetch_failure_returns_ok_false_no_raise(monkeypatch) -> None:
    def _boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(M.urllib.request, "urlopen", _boom)
    w = M.webfetch("http://example.invalid/")
    assert w["ok"] is False
    assert w["error"] == "OSError"
    assert "失败" in w["summary"]
    # 关键：失败也返回记录（跨日 observe 不能因外网挂而写不出活跃日）
    assert w["url"] == "http://example.invalid/"


class _FakeResp:
    def __init__(self, body: bytes, ctype: str, status: int = 200) -> None:
        self._body = body
        self.status = status
        self.headers = type("H", (), {"get_content_type": lambda self=None: ctype})()

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_webfetch_success_html_strips_tags(monkeypatch) -> None:
    html = b"<html><body><h1>Hello</h1><p>World</p></body></html>"
    monkeypatch.setattr(
        M.urllib.request, "urlopen", lambda *a, **k: _FakeResp(html, "text/html")
    )
    w = M.webfetch("http://x/")
    assert w["ok"] is True
    assert w["status"] == 200
    assert w["bytes"] == len(html)
    assert w["truncated"] is True
    assert "Hello" in w["excerpt"] and "<h1>" not in w["excerpt"]


def test_webfetch_success_non_html_keeps_text(monkeypatch) -> None:
    monkeypatch.setattr(
        M.urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResp(b"plain body text", "text/plain"),
    )
    w = M.webfetch("http://x/")
    assert w["ok"] is True
    assert w["excerpt"] == "plain body text"


# ---------- main() 落盘（tmp 路径，绝不碰真实日历） ----------

def _patch_paths(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(M, "EPISODES", tmp_path / "episodes.jsonl")
    monkeypatch.setattr(M, "METRICS", tmp_path / "metrics.json")
    monkeypatch.setattr(M, "OUTBOX", tmp_path / "outbox")
    monkeypatch.setattr(M, "CONFIG", tmp_path / "cfg.json")
    monkeypatch.setattr(M, "DEFAULT_URL", "http://127.0.0.1:1/x")
    monkeypatch.setattr(M, "DEFAULT_READS", [])
    monkeypatch.setattr(M.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))


def test_main_writes_episode_and_metrics(monkeypatch, tmp_path: Path) -> None:
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["x"])
    rc = M.main()
    assert rc == 0
    lines = [ln for ln in M.EPISODES.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    ep = json.loads(lines[0])
    assert ep["executor"] == "chendong_observe_m5.py"
    assert ep["sys_milestone"] == "SYS-M5"
    assert ep["track"] == "observe_no_llm"
    # 外网挂也写出 observe 记录（ok False 不阻断写 episode）
    assert ep["observe"]["webfetch"][0]["ok"] is False
    met = json.loads(M.METRICS.read_text(encoding="utf-8"))
    assert met["episodes_total"] == 1
    assert met["observe_m5_runs"] == 1
    assert met["active_day_count"] == 1  # 只 tmp 里这一天


def test_main_if_new_day_skips_second_run_same_day(monkeypatch, tmp_path: Path) -> None:
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["x"])
    assert M.main() == 0
    before = M.EPISODES.read_text(encoding="utf-8")
    # 同日再跑 --if-new-day → exit 2 且不新增 episode（防倒填活跃日）
    monkeypatch.setattr(sys, "argv", ["x", "--if-new-day"])
    assert M.main() == 2
    assert M.EPISODES.read_text(encoding="utf-8") == before


def test_main_read_extra_root_included(monkeypatch, tmp_path: Path) -> None:
    _patch_paths(monkeypatch, tmp_path)
    extra = tmp_path / "extra.md"
    extra.write_text("# Extra\nbody\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--read", str(extra)])
    assert M.main() == 0
    ep = json.loads(M.EPISODES.read_text(encoding="utf-8").splitlines()[0])
    paths = [r["path"] for r in ep["observe"]["readRoots"]]
    assert str(extra) in paths
