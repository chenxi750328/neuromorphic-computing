#!/usr/bin/env python3
"""陈东·代问老师（老师渠 HTTP 接上）。

按已测的 `chendong_teacher_route.resolve_teacher` 选路（Strata→ollama→回落 DeepSeek），
对选中的 OpenAI 兼容端 `{baseUrl}/chat/completions` 发**一次**请求，取回文本。

只「代问」，不落 episode、不改权、不翻基底。老师 ≠ 主体（teacher_is_not_emit）。
`--dry-run` 只选路不发请求（无网络也可跑）。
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

import chendong_teacher_route as tr

DEFAULT_ASK_TIMEOUT = float(os.environ.get("CHENDONG_TEACHER_ASK_TIMEOUT") or 60.0)


def _post_json(url: str, payload: dict, timeout: float, headers: dict | None = None) -> dict:
    """单独一层，便于单测打桩（不打真网络）。"""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (本机/内网老师)
        return json.loads(resp.read().decode("utf-8"))


def _api_key() -> str | None:
    for name in ("CHENDONG_TEACHER_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        v = os.environ.get(name)
        if v:
            return v
    return None


def _extract(resp: dict) -> dict:
    """老师多是思考模型：`content` 与 `reasoning_content` 分开。缺 choices 视为异常。"""
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return {"ok": False}
    ch = choices[0] if isinstance(choices[0], dict) else {}
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    return {
        "ok": True,
        "text": msg.get("content"),
        "reasoning": msg.get("reasoning_content"),
        "finish_reason": ch.get("finish_reason"),
    }


def _messages(prompt: str, system: str | None) -> list[dict]:
    msgs: list[dict] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def ask_teacher(
    prompt: str,
    *,
    system: str | None = None,
    config_path: Path | None = None,
    timeout: float = DEFAULT_ASK_TIMEOUT,
    max_tokens: int = 512,
    temperature: float = 0.0,
    dry_run: bool = False,
) -> dict:
    """选一次老师，问一次。返回带路由来源与「不是 emit」标签的结果。"""
    resolved = tr.resolve_teacher(config_path, timeout=min(timeout, tr.DEFAULT_TIMEOUT))

    base = {
        "teacher_is_not_emit": True,
        "wrote_episode": False,
        "changed_weights": False,
        "has_neural_substrate": False,
        "route": {
            "chosen": resolved.get("chosen"),
            "engine": resolved.get("engine"),
            "baseUrl": resolved.get("baseUrl"),
            "model": resolved.get("model"),
            "fallback": resolved.get("fallback"),
        },
    }

    if dry_run:
        return {**base, "ok": True, "dry_run": True, "text": None}

    if not resolved.get("ok") or not resolved.get("baseUrl") or not resolved.get("model"):
        return {
            **base,
            "ok": False,
            "reason": "no_route",
            "text": None,
            "probes": resolved.get("probes"),
        }

    url = str(resolved["baseUrl"]).rstrip("/") + "/chat/completions"
    payload = {
        "model": resolved["model"],
        "messages": _messages(prompt, system),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    headers: dict = {}
    key = _api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"

    try:
        resp = _post_json(url, payload, timeout, headers)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
        return {**base, "ok": False, "reason": f"ask_failed: {exc}", "text": None}

    text = None
    ex = _extract(resp)
    if not ex.get("ok"):
        return {**base, "ok": False, "reason": "unexpected_response", "text": None, "raw": resp}

    reasoning = ex.get("reasoning")
    finish = ex.get("finish_reason")
    text = ex.get("text")

    if not text:
        # 思考模型常见：max_tokens 被 reasoning_content 吃光，正文还没开始。
        reason = "truncated_in_reasoning" if (reasoning and finish == "length") else "empty_content"
        return {
            **base,
            "ok": False,
            "reason": reason,
            "text": None,
            "reasoning": reasoning,
            "finish_reason": finish,
            "usage": resp.get("usage"),
        }

    return {
        **base,
        "ok": True,
        "text": text,
        "text_len": len(text),
        "reasoning": reasoning,
        "finish_reason": finish,
        "usage": resp.get("usage"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="陈东代问老师（选路 + 问一次；不落 episode、不改权）")
    ap.add_argument("--prompt", required=True, help="要问老师的话")
    ap.add_argument("--system", default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--timeout", type=float, default=DEFAULT_ASK_TIMEOUT)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true", help="只选路，不发请求（无网络可跑）")
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    args = ap.parse_args()

    res = ask_teacher(
        args.prompt,
        system=args.system,
        config_path=args.config,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        r = res.get("route") or {}
        print(f"老师：{r.get('engine')} / {r.get('model')} @ {r.get('baseUrl')}（fallback={r.get('fallback')}）")
        if res.get("dry_run"):
            print("dry-run：只选路，未发请求。")
        elif res.get("ok"):
            print("---")
            print(res.get("text") or "")
        else:
            print(f"未成：{res.get('reason')}")
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
