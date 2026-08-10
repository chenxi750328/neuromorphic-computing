#!/usr/bin/env python3
"""主机侧 PYNQ 健康巡检（陈正共）· 不烧板、可 cron/loop。

- 周期性 ping/SSH；连续失败写日志 + 可选 webhook/文件告警
- 检测到「从 UP→DOWN」时追加 data/ops/pynq-drop-events.jsonl（在 VC 或 neuro data）
- 不能远程复活已死板，但可：自动记因、避免假「还在跑」、提示串口/上电

用法：
  python3 scripts/neuro_pynq_health_loop.py --once
  python3 scripts/neuro_pynq_health_loop.py --loop 60
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VC = Path("/home/cx/vcompany")
LOG_DIR = VC / "data" / "ops"
EVENT_LOG = LOG_DIR / "pynq-drop-events.jsonl"
STATE = LOG_DIR / "pynq-health-state.json"
DEFAULT_HOST = "192.168.137.3"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def ping_ok(host: str, timeout: int = 2) -> bool:
    r = subprocess.run(
        ["ping", "-c", "1", "-W", str(timeout), host],
        capture_output=True,
        text=True,
    )
    return r.returncode == 0


def ssh_ok(host: str, user: str = "xilinx", password: str = "xilinx") -> bool:
    r = subprocess.run(
        [
            "sshpass",
            "-p",
            password,
            "ssh",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ConnectTimeout=5",
            "-o",
            "PreferredAuthentications=password",
            "-o",
            "PubkeyAuthentication=no",
            f"{user}@{host}",
            "hostname",
        ],
        capture_output=True,
        text=True,
    )
    return r.returncode == 0 and bool((r.stdout or "").strip())


def load_state() -> dict:
    if STATE.is_file():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"last": None, "fail_streak": 0, "up_streak": 0}


def save_state(st: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_event(ev: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with EVENT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")


def probe(host: str) -> dict:
    p = ping_ok(host)
    s = ssh_ok(host) if p else False
    status = "UP" if (p and s) else ("PING_ONLY" if p else "DOWN")
    return {"ts": _now(), "host": host, "ping": p, "ssh": s, "status": status}


def tick(host: str) -> dict:
    st = load_state()
    cur = probe(host)
    prev = st.get("last") or {}
    prev_status = prev.get("status")
    if cur["status"] == "UP":
        st["fail_streak"] = 0
        st["up_streak"] = int(st.get("up_streak") or 0) + 1
    else:
        st["up_streak"] = 0
        st["fail_streak"] = int(st.get("fail_streak") or 0) + 1

    # UP → DOWN 边沿
    if prev_status in ("UP", "PING_ONLY") and cur["status"] == "DOWN":
        ev = {
            "schema": "pynq-drop-event-v1",
            "ts": cur["ts"],
            "host": host,
            "from": prev_status,
            "to": "DOWN",
            "fail_streak": st["fail_streak"],
            "hypotheses": [
                "soft-hang during long MMIO (hw watchdog may still be petted)",
                "eth PHY/link drop",
                "power brownout / cable",
                "kernel oops without stopping petter",
            ],
            "auto_actions": [
                "host_logged",
                "do_not_claim_board_running",
                "await_onboard_net_watchdog_reboot_if_installed",
            ],
        }
        append_event(ev)
        cur["drop_event"] = True
    st["last"] = cur
    save_state(st)
    return cur


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", type=int, default=0, help="秒；0=只跑 once 语义")
    args = ap.parse_args()
    interval = args.loop if args.loop > 0 else 0
    if args.once or interval == 0:
        print(json.dumps(tick(args.host), ensure_ascii=False))
        return 0
    while True:
        print(json.dumps(tick(args.host), ensure_ascii=False), flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    raise SystemExit(main())
