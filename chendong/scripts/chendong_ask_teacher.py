#!/usr/bin/env python3
"""陈东·代问老师（老师渠 HTTP 接上）。

按已测的 `chendong_teacher_route.resolve_teacher` 选路（Strata→ollama→回落 DeepSeek），
对选中的 OpenAI 兼容端 `{baseUrl}/chat/completions` 发**一次**请求，取回文本。

只「代问」，不落 episode、不改权、不翻基底。老师 ≠ 主体（teacher_is_not_emit）。
`--dry-run` 只选路不发请求（无网络也可跑）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_teacher_route as tr
from _paths import ASK_LOG, METRICS, QUOTA_FILE

DEFAULT_ASK_TIMEOUT = float(os.environ.get("CHENDONG_TEACHER_ASK_TIMEOUT") or 60.0)

# 老师引擎 → 成长看板计数（增补 Strata；旧两渠名保留，防丢历史口径）
ENGINE_FIELD = {
    "Strata": "ask_strata_count",
    "Ollama": "ask_ollama_count",
    "DeepSeek API": "ask_deepseek_count",
}
_COUNTER_FIELDS = ("ask_strata_count", "ask_ollama_count", "ask_deepseek_count", "ask_human_count")

# 只有会花外部配额的路要门禁；本机 Strata/ollama 不烧外部配额，不限。
QUOTA_KEY_BY_ENGINE = {"DeepSeek API": "deepseek_flash"}
TZ_OFFSET_HOURS = 8  # Asia/Shanghai


def _today() -> str:
    import datetime as _dt

    return _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=TZ_OFFSET_HOURS))).strftime("%Y-%m-%d")


def quota_status(engine: str | None, quota_file: Path | None = None) -> dict:
    """查该引擎当日配额。本地引擎/未配置 → `applies=False, ok=True`（不拦）。

    日切时（`date` 不是今天）计数归零。只读不写；消费见 `quota_consume`。
    """
    key = QUOTA_KEY_BY_ENGINE.get(engine or "")
    if not key:
        return {"applies": False, "ok": True, "engine": engine, "key": None}
    qf = quota_file or QUOTA_FILE
    data = json.loads(qf.read_text(encoding="utf-8")) if qf.is_file() else {}
    today = _today()
    counts = dict(data.get("counts") or {})
    if data.get("date") != today:
        counts = {k: 0 for k in counts} or {key: 0}  # 日切归零，不沿用昨日
    limits = dict(data.get("limits") or {})
    used = int(counts.get(key) or 0)
    limit = limits.get(key)
    ok = limit is None or used < int(limit)
    return {"applies": True, "ok": ok, "engine": engine, "key": key, "used": used, "limit": limit, "date": today}


def quota_consume(engine: str | None, quota_file: Path | None = None) -> dict:
    """记一次外部配额消费并落盘（本地引擎 no-op）。日切先归零。"""
    st = quota_status(engine, quota_file)
    if not st["applies"]:
        return st
    qf = quota_file or QUOTA_FILE
    data = json.loads(qf.read_text(encoding="utf-8")) if qf.is_file() else {}
    if data.get("date") != st["date"]:
        data["counts"] = {k: 0 for k in (data.get("counts") or {})} or {st["key"]: 0}
        data["date"] = st["date"]
    counts = dict(data.get("counts") or {})
    counts[st["key"]] = int(counts.get(st["key"]) or 0) + 1
    data["counts"] = counts
    data.setdefault("timezone", "Asia/Shanghai")
    qf.parent.mkdir(parents=True, exist_ok=True)
    qf.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {**st, "used": counts[st["key"]]}


def _digest(text: str | None) -> str | None:
    if not text:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def record_ask(result: dict, question: str, *, include_answer: bool = False) -> dict:
    """把一次「代问」落进 `ask-log.jsonl` 并更新 `growth-metrics.json` 计数。

    只记摘要，默认**不落老师正文**（要正文才 `include_answer=True`）。老师 ≠ emit。
    计数按**真实引擎**（Strata/Ollama/DeepSeek API），不是旧的固定两渠名。
    """
    import datetime as _dt

    route = result.get("route") or {}
    engine = route.get("engine")
    rec = {
        "ts": _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=8))).isoformat(),
        "question": question,
        "ok": bool(result.get("ok")),
        "channel": engine,
        "chosen": route.get("chosen"),
        "model": route.get("model"),
        "fallback": route.get("fallback"),
        "reason": result.get("reason"),
        "text_len": result.get("text_len") or 0,
        "text_digest": _digest(result.get("text")),
        "teacher_is_not_emit": True,
        "has_neural_substrate": False,
    }
    if include_answer:
        rec["answer"] = result.get("text")

    ASK_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ASK_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    metrics = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.is_file() else {}
    field = ENGINE_FIELD.get(engine or "")
    if field:
        metrics[field] = int(metrics.get(field) or 0) + 1
    by = dict(metrics.get("ask_by_engine") or {})
    if engine:
        by[engine] = int(by.get(engine) or 0) + 1
    metrics["ask_by_engine"] = by
    metrics["ask_total_count"] = sum(int(metrics.get(k) or 0) for k in _COUNTER_FIELDS)
    metrics["last_ask_at"] = rec["ts"]
    METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rec


def _resolve(config_path, timeout):
    """间接层：默认走已测 resolver；单测可替换本函数而不污染共享模块。"""
    return tr.resolve_teacher(config_path, timeout=timeout)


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
    resolved = _resolve(config_path, min(timeout, tr.DEFAULT_TIMEOUT))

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

    # 外部配额门：回落 DeepSeek API 时先查当日额度，超了不发（本机引擎不拦）。
    engine = resolved.get("engine")
    q = quota_status(engine)
    if q["applies"] and not q["ok"]:
        return {**base, "ok": False, "reason": "quota_exhausted", "text": None, "quota": q}
    quota_consume(engine)  # 记一次尝试（防超发/重试风暴）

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
    ap.add_argument("--no-log", action="store_true", help="不写 ask-log / 不更新成长看板（默认记）")
    ap.add_argument("--log-answer", action="store_true", help="ask-log 里连老师正文一起记（默认只记摘要）")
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
    if not args.dry_run and not args.no_log:
        res["logged"] = record_ask(res, args.prompt, include_answer=args.log_answer)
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
