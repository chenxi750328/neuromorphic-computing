#!/usr/bin/env bash
# 别名：G3 哈希+字表跨进程断点快检（真实现在 chendong_g3_hash_seed0_checkpoint.sh）。
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
exec bash "${DIR}/chendong_g3_hash_seed0_checkpoint.sh" "$@"
