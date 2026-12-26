#!/usr/bin/env bash
# 陈东看板启动入口：http://127.0.0.1:28767/
set -euo pipefail
cd "$(dirname "$0")"
exec "${PYTHON:-python3}" chendong-board-serve.py "$@"
