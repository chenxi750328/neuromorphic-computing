#!/bin/bash
# ci.sh —— 类脑仓同构 CI（母本：江湖 tools/ci.sh，TSK-DEL-0969）
# 用法：bash tools/ci.sh
# 退出码：0=全绿；非 0=有失败
#
# ══════════ 变量区（项目只填这里） ══════════
PROJECT_NAME="类脑"
PROJECT_ROOT="/home/cx/neuromorphic-computing"
ZONES_CHECK_CMD="python3 /home/cx/dptest/.worktrees/tsk-0969/tools/zones-check.py --policy /home/cx/dptest/.worktrees/tsk-0969/data/git-policy.json --project neuromorphic-computing"
PROD_VERSION_CMD="python3 /home/cx/dptest/.worktrees/tsk-0969/tools/prod-version-check.py --policy /home/cx/dptest/.worktrees/tsk-0969/data/git-policy.json --project neuromorphic-computing"
# tests/test_smoke.py 缺 torch。门禁用例里 4 条读 gitignore 的 data/ 或 /home/cx/vcompany，不在本提交里。
# 这里只跑不读这两处的 6 条（tmp_path / 纯函数）。
CI_TEST_CMD="python3 -m pytest tests/test_g3g4g5_goal_gate_promote.py -q --tb=line -k 'not g4_ok and not live_disk and not live_gate and not g4_k1'"
# ══════════ 变量区完 ══════════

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
