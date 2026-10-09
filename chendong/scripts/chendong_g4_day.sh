#!/usr/bin/env bash
# G4 推进面日链：字向量只读 acc + 旧床 L0/L1 旁路（不烧 PL、不训整网 spell）。
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
bash "${DIR}/chendong_g4_embed_day.sh"
bash "${DIR}/chendong_g4_l0_l1_day.sh"
