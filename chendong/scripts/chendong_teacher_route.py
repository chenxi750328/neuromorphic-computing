#!/usr/bin/env python3
"""陈东老师渠 · 动态选择器。

老师不写死：按 `chendong-learn-config.json` 的 `teacherRoute.order` 顺序探测
（模型列表可达 + 目标模型已注册），第一个健康的当本轮老师；都不通才回落 DeepSeek。

只做「选路」，不代问、不落 episode、不改权、不碰基底。老师 ≠ 主体。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import CONFIG

DEFAULT_TIMEOUT = float(os.environ.get("CHENDONG_TEACHER_TIMEOUT") or 3.0)


class RouteUnavailable(RuntimeError):
    """单条老师路不可用（可达性/模型注册失败）。"""


def _get_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "replace")
    return json.loads(raw or "{}")


def _model_ids(payload: dict) -> list[str]:
    """兼容 OpenAI 风格 `{"data":[{"id":...}]}`。"""
    out: list[str] = []
    for item in payload.get("data") or []:
        if isinstance(item, dict) and item.get("id"):
            out.append(str(item["id"]))
    return out


def _model_registered(ids: list[str], alias: str, match: str) -> bool:
    if not ids:
        return False
    if match.startswith("prefix:"):
        prefix = match.split(":", 1)[1]
        return any(i == prefix or i.startswith(prefix) for i in ids)
    return alias in ids


def probe_route(name: str, route: dict, timeout: float = DEFAULT_TIMEOUT) -> dict:
    """探测单条路。返回 {ok, route, endpoint, model, registered, models, error}。"""
    endpoint = str(route.get("modelsUrl") or (str(route.get("baseUrl") or "").rstrip("/") + "/models"))
    alias = str(route.get("modelAlias") or "")
    match = str(route.get("modelMatch") or "exact")
    info: dict = {
        "ok": False,
        "name": name,
        "engine": route.get("engine"),
        "endpoint": str(route.get("baseUrl") or ""),
        "model": alias,
        "registered": False,
        "models": [],
        "error": None,
    }
    try:
        payload = _get_json(endpoint, timeout)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
        info["error"] = f"unreachable: {exc}"
        return info
    ids = _model_ids(payload)
    info["models"] = ids
    if not _model_registered(ids, alias, match):
        info["error"] = f"model not registered: {alias!r} (match={match})"
        return info
    info["ok"] = True
    info["registered"] = True
    return info


def load_teacher_route(config_path: Path | None = None) -> dict:
    cfg = json.loads((config_path or CONFIG).read_text(encoding="utf-8"))
    route = cfg.get("teacherRoute")
    if not isinstance(route, dict):
        raise RouteUnavailable("config missing teacherRoute")
    return route


def resolve_teacher(
    config_path: Path | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    order: list[str] | None = None,
) -> dict:
    """按 order 探测，返回第一条健康的路；全挂则回 fallback。"""
    route = load_teacher_route(config_path)
    routes = route.get("routes") or {}
    names = order or list(route.get("order") or [])
    probes = [probe_route(n, routes.get(n) or {}, timeout) for n in names]
    for probe in probes:
        if probe["ok"]:
            return {
                "ok": True,
                "chosen": probe["name"],
                "engine": probe["engine"],
                "baseUrl": probe["endpoint"],
                "model": probe["model"],
                "probes": probes,
                "fallback": False,
            }
    return {
        "ok": False,
        "chosen": route.get("fallback") or "deepseek-api",
        "engine": "DeepSeek API",
        "baseUrl": None,
        "model": None,
        "probes": probes,
        "fallback": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="陈东老师渠动态选择器（只选路，不代问）")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    args = ap.parse_args()

    result = resolve_teacher(config_path=args.config, timeout=args.timeout)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    for probe in result["probes"]:
        mark = "OK " if probe["ok"] else "DOWN"
        detail = probe["model"] if probe["ok"] else (probe["error"] or "")
        print(f"[{mark}] {probe['name']:<22} {probe['endpoint']}  {detail}")
    if result["fallback"]:
        print(f"→ 两路都不通，回落 {result['chosen']}")
    else:
        print(f"→ 本轮老师：{result['chosen']}（{result['engine']} · {result['model']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
