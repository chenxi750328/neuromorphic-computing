#!/usr/bin/env python3
"""陈东看板：提问走现检查点的考试前向。不教学、不存盘。"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import DASHBOARD_DIR
from chendong_n0_board_ask import ask, exam_sheet

HOST = "127.0.0.1"
PORT = 28767
SERVER_NAME = "ChendongBoard/1.0"


def _facts_state() -> tuple[list[dict], str | None]:
    """取考卷事实；权重/数据缺失时返回降级状态而不是抛异常。"""
    try:
        rows = exam_sheet()
    except Exception as exc:  # noqa: BLE001 - 降级路径要兜住权重缺失/加载失败
        return [], f"{type(exc).__name__}: {exc}"
    if not rows:
        return [], "exam facts empty"
    return rows, None


def _backend_ready() -> tuple[bool, str | None]:
    rows, reason = _facts_state()
    return (not reason and len(rows) > 0), reason


def _json(handler: BaseHTTPRequestHandler, code: int, payload: dict) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


class BoardHandler(BaseHTTPRequestHandler):
    def version_string(self) -> str:
        return SERVER_NAME

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[chendong-board] " + (fmt % args) + "\n")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/board.html"):
            page = (DASHBOARD_DIR / "board.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        if path == "/api/facts":
            rows, reason = _facts_state()
            payload: dict = {"facts": rows, "degraded": reason is not None}
            if reason is not None:
                payload["reason"] = reason
            _json(self, 200, payload)
            return
        if path == "/api/status":
            ready, reason = _backend_ready()
            payload = {"ok": True, "server": SERVER_NAME, "backend_ready": ready, "degraded": not ready}
            if reason is not None:
                payload["reason"] = reason
            _json(self, 200, payload)
            return
        _json(self, 404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            _json(self, 400, {"ok": False, "error": "invalid json"})
            return
        if path != "/api/ask":
            _json(self, 404, {"ok": False, "error": "not found"})
            return
        text = str(body.get("text") or "")
        ready, reason = _backend_ready()
        if not ready:
            _json(self, 503, {"ok": False, "degraded": True, "error": "backend not ready", "reason": reason})
            return
        try:
            result = ask(text)
        except ValueError as exc:
            _json(self, 400, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001 - 前向失败也降级而不是 500 崩
            _json(self, 503, {"ok": False, "degraded": True, "error": f"{type(exc).__name__}: {exc}"})
            return
        _json(self, 200, {"ok": True, **result})


def main() -> None:
    page = DASHBOARD_DIR / "board.html"
    if not page.is_file():
        raise SystemExit(f"missing {page}")
    server = ThreadingHTTPServer((HOST, PORT), BoardHandler)
    print(f"陈东看板 · http://{HOST}:{PORT}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
