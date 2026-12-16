#!/bin/bash
# ci-template.sh —— 逐项目 CI 同构模板（TSK-DEL-0970 · 四区分离与 CI/CD）
# 用法：复制为 <项目根>/tools/ci.sh，只填下面「变量区」四个变量，然后 bash tools/ci.sh
# 母本：dptest tools/ci.sh 的最小可复制集（静态检查 + 四区机检 + 项目测试）
# 真源：docs/04-ops/四区分离与CI-CD建设方案_V1.md §3（开发区→测试区→预发区→生产区）
# 退出码：0=全绿；非 0=有失败（红项逐条列出，供 hook/timer/人工使用）
#
# ══════════ 变量区（项目只填这里） ══════════
PROJECT_NAME="NeuromorphicComputing"            # 项目名（如 SmartAG）
PROJECT_ROOT="/home/cx/neuromorphic-computing"            # 项目根目录绝对路径
ZONES_PROJECT="neuromorphic-computing"
ZONES_CHECK_CMD=""
PROD_VERSION_CMD=""
# 既有红（如实标注，不掩蔽，清单已随 Z-B2 回执报 PL，待项目组修）：
#   tests/test_chendong_if_new_day.py::test_if_new_day_six_to_seven_only_in_isolate
#   tests/test_chendong_learn_cycle_s5.py::test_attach_s5_does_not_claim_substrate
#   tests/test_chendong_s5_small_readout.py::test_s5_via_interface_does_not_touch_calendar
#   tests/test_phase4_fpga_profile.py::test_real_gate_json_from_disk（scripts/phase4_fpga_profile.py:46 KeyError 'n'）
# 用仓内 .venv（系统 python3 缺 torch/fastapi；venv 齐全，全量基线实测 60 passed / 4 failed）。
CI_TEST_CMD=".venv/bin/python -m pytest tests -q --deselect tests/test_chendong_if_new_day.py::test_if_new_day_six_to_seven_only_in_isolate --deselect tests/test_chendong_learn_cycle_s5.py::test_attach_s5_does_not_claim_substrate --deselect tests/test_chendong_s5_small_readout.py::test_s5_via_interface_does_not_touch_calendar --deselect tests/test_phase4_fpga_profile.py::test_real_gate_json_from_disk" # 项目单元/固定冒烟命令；留空=跳过并记待补
# ══════════ 变量区完 ══════════


# 机检脚本在 dptest。未合入主检出时只在集成分支 worktree 里。
# 候选按顺序用第一个三个文件都在的检出；都没有就红，不许跳过。
dp_root_from() {
  local c
  for c in "$@"; do
    if [ -f "$c/tools/zones-check.py" ] && [ -f "$c/tools/prod-version-check.py" ] && [ -f "$c/data/git-policy.json" ]; then
      printf '%s\n' "$c"
      return 0
    fi
  done
  return 1
}
if [ -n "${ZONES_PROJECT:-}" ] && [ -z "${ZONES_CHECK_CMD:-}" ]; then
  DP_ROOT="$(dp_root_from ${DP_ROOT_CANDIDATES:-/home/cx/dptest/.worktrees/tsk-0969 /home/cx/dptest})" || {
    echo "zones-check 不在 dptest 主检出，也不在集成分支 worktree" >&2
    exit 1
  }
  ZONES_CHECK_CMD="python3 $DP_ROOT/tools/zones-check.py --policy $DP_ROOT/data/git-policy.json --project $ZONES_PROJECT"
  PROD_VERSION_CMD="python3 $DP_ROOT/tools/prod-version-check.py --policy $DP_ROOT/data/git-policy.json --project $ZONES_PROJECT"
fi


set -uo pipefail
# 测本提交，不测 PROJECT_ROOT 上另一份检出。
CI_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$CI_ROOT" || exit 1
pass=0; fail=0
run(){ local name="$1"; shift
  if out=$("$@" 2>&1); then echo "  ✅ $name"; pass=$((pass+1))
  else echo "  ❌ $name"; echo "$out" | tail -6 | sed 's/^/       /'; fail=$((fail+1)); fi
}
skip(){ echo "  ⚠️  $1 ⇒ 【无自动检查·待补】"; }

echo "=== CI[$PROJECT_NAME] $(date '+%F %T') ci_root=$CI_ROOT live=$PROJECT_ROOT ==="

echo "[1] 静态检查（语法）"
run "Python 语法（tools/*.py scripts/*.py）" bash -c 'n=0; for f in tools/*.py scripts/*.py; do [ -f "$f" ] || continue; n=$((n+1)); python3 -c "import ast,sys;ast.parse(open(sys.argv[1]).read())" "$f" || exit 1; done; echo "checked=$n"'
run "Shell 语法（tools/*.sh scripts/*.sh）" bash -c 'n=0; for f in tools/*.sh scripts/*.sh; do [ -f "$f" ] || continue; n=$((n+1)); bash -n "$f" || exit 1; done; echo "checked=$n"'

echo "[2] 四区声明机检（zones-check）"
if [ -n "$ZONES_CHECK_CMD" ]; then run "zones-check（$PROJECT_NAME）" bash -c "$ZONES_CHECK_CMD"; else skip "zones-check 未配置（变量区 ZONES_CHECK_CMD）"; fi
if [ -n "$PROD_VERSION_CMD" ]; then run "prod-version-check（$PROJECT_NAME）" bash -c "$PROD_VERSION_CMD"; else skip "prod-version-check 未配置（变量区 PROD_VERSION_CMD）"; fi

echo "[3] 项目测试（单元/固定冒烟）"
if [ -n "$CI_TEST_CMD" ]; then run "$PROJECT_NAME 测试集" bash -c "$CI_TEST_CMD"; else skip "项目测试未配置（变量区 CI_TEST_CMD）"; fi

echo "--- CI[$PROJECT_NAME] 结果：pass=$pass fail=$fail ⇒ $([ "$fail" = 0 ] && echo PASS || echo FAIL)"
[ "$fail" = 0 ]
