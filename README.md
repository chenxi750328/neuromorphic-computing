# 类脑计算项目（启动包）

> **评审入口**：在 Cursor 按 `Ctrl+P` 输入 **`评审入口`** 或 **`项目看板`**（聊天气泡里的 `file://` 链接点不开，属正常）。  
> **自驱 hook**：须以 **本目录为工作区根** 打开 Cursor；父目录 `/home/cx` 不会触发类脑唤醒。恢复记忆见 [docs/恢复记忆_陈正共.md](docs/恢复记忆_陈正共.md)。  
> 文件：[评审入口.md](评审入口.md) · [docs/项目看板.md](docs/项目看板.md) · [docs/TR1_评审材料清单.md](docs/TR1_评审材料清单.md)

## 项目目标

> **当前主线**：`main`（N0 完备架构与 16 条备选已合入 `main`；`main` 之外为待收尾/归档分支）。

**江湖 / OpenClaw 身份**：本条线由 **陈正共**（`cursor_陈正共`）负责设计开发；江湖 Agent ID **ChenZhengGong**，OpenClaw 建议 **`chenzhenggong`**；恢复记忆入口见 `agentfuture/docs/恢复记忆_陈正共.md`。

在现有算力上**完成类脑计算能力闭环**：具备类脑相关的**训练**与**推理**，并面向 **小样本学习**、**自学习（持续/在线学习）**、**低能耗**（**设计目标，未实测**——仓库当前无功耗/能量测量数据，见 issue #2）等特性做设计与验证。  
**部署形态不限**：云端、本地工作站、嵌入式或产线侧（例如自动贴膜机等）均为可选场景，而非项目边界。

**已有资源**：Windows + WSL + RTX 4090 + FPGA 开发板 + 昇腾 ATLAS 200DK A2。

## 任务 1：资料搜集 + 每日进展报告

### 建议持续跟踪的资料方向

| 方向 | 说明 | 关键词 / 入口 |
|------|------|----------------|
| 学术与综述 | SNN、神经形态计算、可塑性 | *spiking neural network*, *neuromorphic*, *few-shot*, *continual learning* |
| 训练与仿真 | 类脑/脉冲网络工具链 | [snnTorch](https://github.com/jeshraghian/snntorch), [Norse](https://github.com/norse/norse), [Brian2](https://brian2.readthedocs.io/), [NEST](https://www.nest-simulator.org/) |
| 小样本 / 自学习 | 元学习、增量学习、生物启发可塑性 | meta-learning, continual learning, STDP（与任务对齐时再收窄） |
| 硬件与能效 | 神经形态芯片、稀疏与事件驱动 | Intel Loihi / Loihi 2、SpiNNaker、国产类脑平台公开资料 |
| 部署与压缩 | 低能耗（设计目标，未实测）、定点化、蒸馏 | 量化、剪枝、**事件相机**（若某场景需要高速视觉） |
| 你已有算力 | 研发训练 / 异构验证 | PyTorch + CUDA（4090）；**昇腾** CANN + MindSpore / ONNX（以 Atlas 200DK 文档为准） |
| FPGA | 加速或接口定制 | 定点化、并行脉冲累加、与 CPU/GPU/NPU 协同的数据流 |

### 每日报告（飞书）

1. 在飞书群创建「自定义机器人」，复制 Webhook 地址。  
2. 在 WSL 中设置环境变量（可写入 `~/.bashrc` 或本目录 `.env`，勿提交密钥）：

```bash
export NEUROMORPHIC_FEISHU_WEBHOOK="https://open.feishu.cn/open-apis/bot/v2/hook/xxxxxxxx"
```

3. 手动试发：

```bash
cd <仓库根目录>
python3 scripts/daily_progress_report.py
```

4. 定时（crontab 示例见 `crontab.example`）。

报告正文维护在 `reports/daily_progress.md`（按日追加或覆盖「当日」小节均可，脚本会读取该文件）。

## 任务 2：需求分析 → 设计 → 开发 → 验证（阶段划分）

1. **需求**：v0 [docs/requirements_v0.md](docs/requirements_v0.md) · **v1（评审基线）** [docs/requirements_v1.md](docs/requirements_v1.md)（**MNIST + Phase1 SNN 仿真**）。  
2. **流程**：研究轨 IPD/QA 裁剪 [docs/IPD-QA流程裁剪_待VP总裁批准.md](docs/IPD-QA流程裁剪_待VP总裁批准.md) · CI：`python3 scripts/qa-neuro-baseline-run.py --tier ci`（需 verilator/yosys，见「本地 CI 与测试」）
2. **设计**：训练/推理软件栈、数据与实验协议、多硬件分工（4090 / Atlas / FPGA）、能效与精度 KPI。  
3. **开发**：在 WSL 内统一版本管理；昇腾与 FPGA 侧各自子目录与构建说明（后续补充）。  
4. **验证**：可复现实验、基准任务（含小样本/自学习子集）、能耗与延迟测量（**能耗/延迟目前未测，属后续工作**）；工业场景（如贴膜机）在 KPI 明确后作为场景验收之一。

## Phase 1 快速跑（MNIST + SNN）

```bash
cd <仓库根目录>
python3 -m pip install -r requirements.txt
python3 scripts/train_mnist_snn.py --seed 42 --epochs 10
```

输出：`runs/<时间戳>/metrics.json`、`checkpoint.pt`。仅评估：`--eval-only --checkpoint runs/.../checkpoint.pt`。

## 本地 CI 与测试（干净 clone）

### 依赖

- `tests/`：只用 `pytest`（见 `requirements.txt`）。
- **`python3 scripts/qa-neuro-baseline-run.py --tier ci` 需要 `verilator` 与 `yosys`**（开源 RTL 仿真 / 综合门；
  不依赖 Vivado）：`N-CI-VERILATOR`、`N-CI-YOSYS-S1` 等门缺工具会 fail。

```bash
# Debian / Ubuntu（WSL 同）
sudo apt-get update && sudo apt-get install -y verilator yosys
verilator --version && yosys -V    # 自检
```

### 跑测试

```bash
python3 -m pytest tests/ -q
```

- 干净 clone **不含**本地私有数据（`.gitignore` 的 `data/`、`chendong/data/*`、以及
  `/home/cx/vcompany/data/neuromorphic-milestones.json`）：依赖它们的 live 断言会
  **`skip` 并写明缺哪份文件**（不再失败；issue #11 口径「需私有数据 + 标注」）。
- 里程碑真源路径可配置：`NEURO_MILESTONES=/path/milestones.json`（直指文件）或
  `VCOMPANY_ROOT=/path/vcompany`（取 `data/neuromorphic-milestones.json`）；不设时默认 vcompany 路径。
- 带 `tmp_path` 夹具的单测在干净 clone 照常跑，不依赖私有数据。

### 分支提示

**默认分支 `main` 不是这条线的最新进展**：N0 两方案对比（TSK-DEL-1144/1145/1147/1149）与
12-25~12-30 日报告在 `feature/n0-full-arch-interface`（尚未合入 `main`；两线自 `3442659` 分叉，
main 领先 13 条、该分支领先 10 条）。是否合入 `main` 由 PL/总裁按流程决定；在此之前看 N0 最新材料请用该分支。

## 陈东看板（chendong）

陈东独立栈的最小可运行看板：提问走现检查点的考试前向（不教学、不改检查点）。

### 快速启动

```bash
cd <仓库根目录>
bash chendong/scripts/start-chendong-board.sh
# 打开 http://127.0.0.1:28767/
```

依赖：`torch`、`snntorch`（见 `requirements.txt`）。仅列出考卷问法与状态时无需权重：
后端未就绪会明确显示「降级」与原因，不会崩。

### 检查点权重（GitHub Release）

权重不入库，随 Release 发布；缺失时看板降级运行。

| 文件 | Release 标签 | 大小 | SHA256 |
|------|--------------|------|--------|
| `n0-full-arch-rerun-20260929-seed0-char.pt` | `v0.1-board-weights` | 368294 B | `5c289a93b0f538a3dc0e5c7cb6a3aff24672bcb60e6b683e6a86b70d68a1c1ad` |
| `n0-answer-spell-20261002-seed2-e80-prev-w-ctr0.5-ctrspk-ctr2.pt` | `v0.1-board-weights` | 175234 B | `b630f5b7630887e27bb54c480d2baf413f995d166520a8c0707c3557facf3631` |

下载与校验（放到 `chendong/data/body/`）：

```bash
mkdir -p chendong/data/body
gh release download v0.1-board-weights -R chenxi750328/neuromorphic-computing -D chendong/data/body
sha256sum chendong/data/body/n0-full-arch-rerun-20260929-seed0-char.pt \
          chendong/data/body/n0-answer-spell-20261002-seed2-e80-prev-w-ctr0.5-ctrspk-ctr2.pt
```

**降级说明**：权重缺失或加载失败时，`/api/status` 返回 `backend_ready=false`、`degraded=true`
并在 `reason` 写明原因；`/api/facts` 返回 `degraded=true`；`/api/ask` 返回 503 且 `degraded=true`。
看板页面顶部会显示降级提示，不崩、不静默返回假答案。

### 接口

| 路径 | 说明 |
|------|------|
| `GET /` | 看板页面（`chendong/dashboard/board.html`） |
| `GET /api/status` | `{ok, server, backend_ready, degraded, reason?}`，`server` 为 `ChendongBoard/1.0` |
| `GET /api/facts` | `{facts: [{label, exam, answer}...], degraded, reason?}`，考卷 20 条 |
| `POST /api/ask` | `{text}` → `{ok, answer, k_stop, stop_reason, ...}`；未就绪 503 |

### 自测

```bash
# 干净环境（无权重、不下载 Release）即可跑：
cd chendong/scripts
python3 -m pytest test_chendong_exam_facts.py test_s5_vocab.py -q

# 下载权重后跑完整看板测试：
python3 -m pytest test_chendong_n0_board_ask.py test_chendong_n0_board_ask_hydrate.py -q
```

## Git 仓库

| 项 | 值 |
|----|-----|
| **远端** | https://github.com/chenxi750328/neuromorphic-computing |
| **与江湖关系** | 与 `agent-jianghu` **并列独立仓**，不随 `/home/cx` 父目录提交 |
| **凭证** | 本机 `gh` CLI 已登录 `chenxi750328` |
| **提交署名** | 每条 commit 须含 **陈正共** 或 **ChenZhengGong**（见 [CONTRIBUTING.md](CONTRIBUTING.md)） |
| **TR1 拍板纪要** | [docs/会议纪要_TR1总裁拍板_20260528.md](docs/会议纪要_TR1总裁拍板_20260528.md) |

## 目录

```
neuromorphic-computing/
  README.md
  CONTRIBUTING.md
  docs/项目看板.md
  docs/会议纪要_TR1总裁拍板_20260528.md
  docs/TR1_评审材料清单.md
  docs/requirements_v0.md
  docs/requirements_v1.md
  chendong/            # 陈东独立栈（board + data + scripts）
  requirements.txt
  reports/
  scripts/
```

---

*维护人：陈正共 · 报告日期以 daily_progress / 看板为准。*
