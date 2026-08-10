#!/bin/bash
# PYNQ 板侧：网口/链路自愈（陈正共）
# 与 neuro-hw-watchdog（CPU硬挂复位）互补：
# - eth0 无 carrier / 无地址 持续 N 次 → 试 ifup / 最后 reboot
# - 长任务 MMIO 软挂若仍在喂狗，硬狗救不了 → 本脚本管「网死」；任务狗另见 host 监控
set -euo pipefail
PASS="${PYNQ_SUDO_PASS:-${PYNQ_PASS:-xilinx}}"
IFACE="${PYNQ_IFACE:-eth0}"
FAIL_NEED="${PYNQ_NET_FAIL_NEED:-5}"   # 连续失败次数
SLEEP_SEC="${PYNQ_NET_SLEEP_SEC:-20}"
STATIC_IP="${PYNQ_STATIC_IP:-192.168.137.3}"

sudo_cmd() { echo "$PASS" | sudo -S "$@"; }

UNIT_TMP="$(mktemp)"
SCRIPT_TMP="$(mktemp)"

cat >"$SCRIPT_TMP" <<'EOS'
#!/bin/bash
IFACE="${PYNQ_IFACE:-eth0}"
FAIL_NEED="${PYNQ_NET_FAIL_NEED:-5}"
SLEEP_SEC="${PYNQ_NET_SLEEP_SEC:-20}"
STATIC_IP="${PYNQ_STATIC_IP:-192.168.137.3}"
fail=0
log() { logger -t neuro-net-watchdog "$*"; echo "$(date -Is) $*"; }
while true; do
  ok=1
  # carrier
  if [[ -f /sys/class/net/$IFACE/carrier ]]; then
    car=$(cat /sys/class/net/$IFACE/carrier 2>/dev/null || echo 0)
    [[ "$car" == "1" ]] || ok=0
  else
    ok=0
  fi
  # has ipv4
  if ! ip -4 addr show dev "$IFACE" | grep -q "inet "; then
    ok=0
  fi
  if [[ $ok -eq 1 ]]; then
    fail=0
  else
    fail=$((fail+1))
    log "net_fail=$fail iface=$IFACE"
    # 尝试拉起
    ip link set "$IFACE" up 2>/dev/null || true
    # 若无地址，尝试静态（与仓库 interfaces 一致）
    if ! ip -4 addr show dev "$IFACE" | grep -q "inet "; then
      ip addr add ${STATIC_IP}/24 dev "$IFACE" 2>/dev/null || true
    fi
    if [[ $fail -ge $FAIL_NEED ]]; then
      log "REBOOT after net_fail=$fail"
      sync
      /sbin/reboot
    fi
  fi
  sleep "$SLEEP_SEC"
done
EOS

cat >"$UNIT_TMP" <<EOF
[Unit]
Description=Neuro PYNQ ethernet self-heal / reboot (ChenZhengGong)
After=network.target neuro-hw-watchdog.service
Wants=network.target

[Service]
Type=simple
Environment=PYNQ_IFACE=$IFACE
Environment=PYNQ_NET_FAIL_NEED=$FAIL_NEED
Environment=PYNQ_NET_SLEEP_SEC=$SLEEP_SEC
Environment=PYNQ_STATIC_IP=$STATIC_IP
ExecStart=/usr/local/bin/neuro-net-watchdog.sh
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

echo "[1/3] install /usr/local/bin/neuro-net-watchdog.sh"
sudo_cmd cp "$SCRIPT_TMP" /usr/local/bin/neuro-net-watchdog.sh
sudo_cmd chmod 755 /usr/local/bin/neuro-net-watchdog.sh

echo "[2/3] install systemd unit"
sudo_cmd cp "$UNIT_TMP" /etc/systemd/system/neuro-net-watchdog.service
sudo_cmd chmod 644 /etc/systemd/system/neuro-net-watchdog.service
sudo_cmd systemctl daemon-reload
sudo_cmd systemctl enable --now neuro-net-watchdog.service

rm -f "$UNIT_TMP" "$SCRIPT_TMP"
echo "[3/3] verify"
systemctl is-active neuro-net-watchdog.service
systemctl is-enabled neuro-net-watchdog.service
echo "PYNQ_NET_WATCHDOG_ENABLE_OK"
