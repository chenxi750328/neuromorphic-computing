"""陈东独立栈 · 路径真源（不依赖 vcompany / OpenClaw）。"""
from __future__ import annotations

import os
from pathlib import Path

CHD_ROOT = Path(__file__).resolve().parents[1]
NEURO_ROOT = CHD_ROOT.parent
CONFIG = CHD_ROOT / "config/chendong-learn-config.json"
DATA = Path(os.environ.get("CHENDONG_DATA") or (CHD_ROOT / "data"))
WAKE = DATA / ".chendong-brain-wake"
TODOS = DATA / ".cerebellum-todos.json"
EPISODES = DATA / "learning-episodes.jsonl"
METRICS = DATA / "growth-metrics.json"
ASK_LOG = DATA / "ask-log.jsonl"
OUTBOX = DATA / "outbox"
MEMORY_RAG = Path(os.environ.get("CHENDONG_MEMORY_RAG") or Path.home() / "agentfuture/shared_rag/private/陈东/近期记忆.md")
BOARD_CONFIG = CHD_ROOT / "config/chendong-board-config.json"
CHAT_LOG = DATA / "chat-messages.jsonl"
BOARD_LIVE = DATA / "board-live.json"
INBOX_CHD = DATA / ".chendong-chat-inbox.json"
INBOX_CZG = DATA / "inbox" / "to-chenzhengong.jsonl"
DASHBOARD_DIR = CHD_ROOT / "dashboard"
QUOTA_FILE = DATA / "daily-quota.json"
