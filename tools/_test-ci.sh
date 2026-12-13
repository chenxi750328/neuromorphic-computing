#!/usr/bin/env bash
# 本仓 tools/ci.sh 的三阶自证（R-20261211）
# 一阶：检出里有坏 Python，必须红
# 二阶：同样的脚本、没有坏文件，必须绿
# 三阶：删掉最后的失败退出行之后，一阶那种坏检出变成退出码 0。
#       真脚本若已经没有这一行，一阶不会红，本测试失败。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/tools/ci.sh"
PASS=0; FAIL=0
ok() { PASS=$((PASS+1)); echo "  ok: $1"; }
bad() { FAIL=$((FAIL+1)); echo "  BAD: $1"; }

T="$(mktemp -d)"
prep() {
  local dest="$1"
  mkdir -p "$dest/tools"
  sed -e 's|^ZONES_PROJECT=.*|ZONES_PROJECT=""|' \
      -e 's|^ZONES_CHECK_CMD=.*|ZONES_CHECK_CMD=""|' \
      -e 's|^PROD_VERSION_CMD=.*|PROD_VERSION_CMD=""|' \
      -e 's|^CI_TEST_CMD=.*|CI_TEST_CMD=""|' \
      "$SRC" > "$dest/tools/ci.sh"
  chmod +x "$dest/tools/ci.sh"
}

prep "$T/bad"
printf 'def (\n' > "$T/bad/tools/bad.py"
set +e
out1="$(bash "$T/bad/tools/ci.sh" 2>&1)"
rc1=$?
set -e
if [[ "$rc1" -ne 0 && "$out1" == *FAIL* ]]; then ok "坏 Python 必须红"; else bad "坏 Python 未红 rc=$rc1"; fi

prep "$T/good"
set +e
out2="$(bash "$T/good/tools/ci.sh" 2>&1)"
rc2=$?
set -e
if [[ "$rc2" -eq 0 && "$out2" == *PASS* ]]; then ok "没有坏文件必须绿"; else bad "干净副本未绿 rc=$rc2"; fi

prep "$T/stripped"
printf 'def (\n' > "$T/stripped/tools/bad.py"
# 只删最后那条失败退出，其余保持不动
sed -i '$ { /^\[ "$fail" = 0 \]$/d }' "$T/stripped/tools/ci.sh"
set +e
out3="$(bash "$T/stripped/tools/ci.sh" 2>&1)"
rc3=$?
set -e
if [[ "$rc3" -eq 0 && "$out3" == *FAIL* && "$rc1" -ne 0 ]]; then
  ok "删掉失败退出行后，同样的坏检出变成退出码 0"
else
  bad "失败退出行删了仍红，或一阶本来就没红 rc3=$rc3 rc1=$rc1"
fi

rm -rf "$T"
echo "--- pass=$PASS fail=$FAIL"
[[ "$FAIL" -eq 0 ]]
