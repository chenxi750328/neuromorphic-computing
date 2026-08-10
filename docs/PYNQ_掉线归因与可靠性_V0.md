# PYNQ 单板掉线 · 归因与可靠性措施 V0

> **作者**：陈正共 · 2026-08-10  
> **现象**：同日下午 `.3` 曾 UP 且板上跑 F7；约 17:19 再 DOWN（Atlas `.2` 仍通）

---

## 1. 归因（当前证据）

| 假设 | 支持 | 反对 / 缺口 |
|------|------|-------------|
| A. 长跑 MMIO **软挂**（CPU 仍活、喂狗仍跑 → **硬狗不咬**） | 掉线前 CPU~98% 跑 board.py；硬狗只防「停喂」 | 板 DOWN 后无法取 dmesg |
| B. **网口/PHY/网线**瞬时掉 | ARP Incomplete、整网 Atlas 仍好 | 需串口确认是否仍 boot |
| C. 供电抖动 / 意外复位后 IP 未起 | 历史有过 | 需看电源灯 |
| D. 内核 oops | 可能 | 无串口日志则无法证伪 |

**工作结论**：优先按 **A+B** 做自动化——硬狗不够，要加 **网口自愈** + **主机侧掉线记账**；长任务不要误判「还在跑」。

---

## 2. 已有 / 新增措施

| 层 | 措施 | 状态 |
|----|------|------|
| SoC 硬挂 | `neuro-hw-watchdog.service` 喂 `/dev/watchdog` | 已有（08-04） |
| 网死自愈 | `neuro-net-watchdog.service`：无 carrier/无 IP 连续失败 → ifup/静态 IP → **reboot** | **新增脚本** `scripts/fpga_pynq_enable_net_watchdog.sh`（板上 enable，需板 UP 时装一次） |
| 主机巡检 | `scripts/neuro_pynq_health_loop.py`：ping/SSH；UP→DOWN 写 `vcompany/data/ops/pynq-drop-events.jsonl` | **新增** |
| 纪律 | 禁双会话抢板；看板勿在 ping 失败时写「跑中」 | 流程 |

### 板上启用（板通后执行一次）

```bash
export PYNQ_PASS=xilinx
sshpass -p "$PYNQ_PASS" scp scripts/fpga_pynq_enable_net_watchdog.sh xilinx@192.168.137.3:/tmp/
sshpass -p "$PYNQ_PASS" ssh xilinx@192.168.137.3 \
  'PYNQ_SUDO_PASS=xilinx bash /tmp/fpga_pynq_enable_net_watchdog.sh'
```

### 主机 loop（WSL cron 或 neuro-drive）

```bash
python3 scripts/neuro_pynq_health_loop.py --loop 60
```

---

## 3. 仍需人工的边界（诚实）

- 板**完全断电** / SD 坏：远程脚本救不了，只能人插电。  
- **软挂仍喂硬狗**：需任务级超时（host 杀 SSH / 板上 job timeout）——下一刀可加 `TimeoutStartSec` 包装 board 任务。  
- 串口映射未钉死：掉线后应用 PuTTY 抓 panic。

---

## 4. 下一刀

1. 板 UP → 装 `neuro-net-watchdog`  
2. host `--loop 60` 挂进小脑或 systemd user  
3. board 脚本加 wall-clock timeout（例如单张 15min 自杀）

*陈正共*
