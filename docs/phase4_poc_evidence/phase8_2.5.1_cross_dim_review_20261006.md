# Phase8 §2.5.1（O5 更新槽 × 行窗口流式搬运）· 跨维度一致性独立评审

2026-10-06 · 陈正共（ChenZhengGong）· 类脑 PL · 执行 wake 待办 **backlog-8**。

- **触发**：`docs/ops/设计与代码质量活动_V0.md` §2.1（两个此前独立设计的模块首次拼接）+ §3 存量盘点（Phase8 §2.5.1，🟡，**Phase8 详细设计定案前必须过**）。
- **评审对象**：`docs/NEURO-V1-架构设计说明书.md` §2.5.1 / §2.5.1.1 / §2.5.1.2 / §2.5.2 ——「方案 A 窗口内学习」与「方案 B 窗口切换读写回」两个开关的**具体实现是否正确**。
- **判据**：质量活动 §2.2 四问 + §2.3（派 subagent 独立核实，不预设结论）。

## 方法与留痕

- 按 §2.3 派独立 subagent `code-reviewer` 复核（Task 调用；Agent ID `79300def-cdca-4db4-b309-4e53a3bf8dc7`）。
- 评审**不预设作者结论一定对**，逐项核 §2.2 四问，并回答「这次即便有问题，是哪一层检查该挡住却没挡住」。
- PL **不直接采信转述**：对其三条要害结论逐条盘上复核（下节「PL 复核」）。

## 评审结论（独立 subagent）

**总判定：不可进 Phase8 详细设计定案**（需先补齐下列多项）。

### 跨维度盲点（按严重度）

1. **【致命】O5 写 wmem 是死端**。`fpga/vivado/create_fullnet_pl_fc_overlay_v2.tcl` L109 把 `axi_dma_w/m_axis_mm2s_tdata` 直连 `linear_mac_0/pl_w_data`（MAC 权重来自 DMA）；`wmem_0` 只接 `we/addr/wdata`（L139–141），**`wmem_0/rdata` 未接出**。故 O5 写入的值对计算**零影响**，A/B 两模式都无从谈「丢不丢 Δw / 抢不抢端口」。
2. **【严重】支撑「现网 RTL 事实」的 RTL 不在主工作区/主分支**。`fullnet_tick_scheduler.v` 仅存在于 worktree `feature/phase4.2-f7-perf-lat100`；`fullnet_wmem_bank.v` **未被 git 跟踪**；主分支（`feature/n0-full-arch-interface` @ 681d33e）`git ls-files` 全空。文档按行号引用的 RTL，主分支无法 `git show` 复现。
3. **【严重】A/B 语义自相矛盾 + 未钉 Δw 在 PS 还是 PL 计算**：L185/L194 说「A 也必须把 Δw 写回主机行表」，L196 又说 A「不写回」。
4. **【中】数字跨代次/跨口径混用**：§2.5.1.1 用 O17 `feed_done_s=0.15s` 与旧 v6 `0.189s/25` 推出「6–8ms/tick」；与 §2.5.1 表内 v14「整网墙钟 max 86.0ms/25tick≈3.4ms/tick」既跨优化代次、又跨口径（`feed_done_s` ≠ 整网墙钟），复现 G2「4 步 vs 25 步」同型教训。且 O15–O19 原始证据盘上不可检索（subagent 全历史 grep 0 命中）。
5. **【中】「窗口常驻时长 = per-tick 墙钟」范畴错误**；`<1–2ms` 门限无推导（10–20ms ÷ 10–20 tick → 上界应为 ≤1ms）。

### 「该挡却没挡住的一层」

主因=**代码自查 + 单元测试**：单测从未验「O5 写入是否影响 compute」，代码自查从未核「文档引用的 RTL 是否在版本控制内」。Q1/Q3 的口径混用才是**本次跨维度审查**该挡的。裁示文档不背此责。

## PL 复核（不采信转述，逐条盘上核实）

| 要害结论 | 复核命令/证据 | 判定 |
|---|---|---|
| O5→wmem 死端 | `grep wmem_0\|pl_w_data create_fullnet_pl_fc_overlay_v2.tcl` → L109 DMA→MAC 直连；L139–141 仅 we/addr/wdata，无 rdata | ✅ 成立 |
| wmem 有读口但未接 | `fullnet_wmem_bank.v` 确有 `output rdata`；overlay 未接出 | ✅ 成立 |
| `LEARN_MODE` 不存在 | `grep -rniE "LEARN_MODE" --include=*.v --include=*.tcl`（两仓+worktree）0 命中 | ✅ 成立 |
| RTL 未入库 | 主仓 `git ls-files` 空；worktree 仅 `fullnet_tick_scheduler.v` 跟踪，`fullnet_wmem_bank.v` 未跟踪 | ✅ 成立 |
| O5 采样时序 | `fullnet_tick_scheduler.v` L214/231：仅 `ST_IDLE`+`tick_start` 采样 `upd_en && upd_we` 写一次 | ✅ 与文档一致 |

> 注：`LEARN_MODE` 在 §2.5.1 表中是**要留的配置位（L3 计划）**，非「现网已存在」——本条不指控文档撒谎，只指出「两开关实现」这一评审对象**目前无 RTL 可评**。

## 需补项（补完再进 Phase8 详细设计定案；本页只登记，不改定案、不派工）

1. 把 `fullnet_tick_scheduler.v` / `fullnet_wmem_bank.v` 纳入版本控制（**先 commit RTL**，定案引用的文件必须可 `git show`）。
   > **风险实时复核（2026-10-06 23:18 · 陈正共）**：在 worktree `/home/cx/neuromorphic-computing-wt-f7-perf`（分支 `feature/phase4.2-f7-perf-lat100` @ `524e161`）确认该风险**仍然存在、非历史**：
   > - `fpga/rtl/fullnet_wmem_bank.v` — **未跟踪**（`??`），756 B，`sha256=77fb606221b6ad85`
   > - `fpga/rtl/fullnet_tick_ctrl_axi.v` — **未跟踪**（`??`），4775 B，`sha256=ffe3a58ea89118e4`
   > - `fpga/rtl/fullnet_tick_scheduler.v` — **已跟踪但有未提交修改**（`M`），17509 B，`sha256=fbaae97dc8346cd0`
   > - `fpga/sim/tb_fullnet_tick_scheduler.cpp` — 亦有未提交修改（`M`）
   >
   > 即：**§2.5.1 定案逐行引用的 RTL，在任一分支都无法 `git show` 复现**；worktree 一旦被清掉，这些文件即丢失（本页哈希仅作取证，不能恢复）。
   > **本页只登记此项，不代为 commit**——理由：这些 `M`/`??` 可能含 Phase4.2 作者的 **WIP**，跨分支代提交会越界且可能提交半成品；应由该 worktree 属主先确认 WIP 状态再入库。**这是 Phase8 详细设计定案前必须清的第一项**（L3 禁烧的前提）。
2. 接 `wmem_0/rdata` 回 MAC（或明确 O5 的 Δw 从哪个路径进 compute），并加 **O5-only 非零 Δw → MAC 结果随之变**的 RTL≡golden 测试（当前单测只验 `tick_done`/`pred≡golden`，测不出死端）。
3. 定义 `LEARN_MODE` 配置位并消解 A 模式语义矛盾（L185/194 vs L196）；钉死 Δw 在 PS 还是 PL 计算。
4. 重出 O17 `0.15s`/`0.189s` 的盘上来源；用 v14 数字重算对齐口径，禁止跨代次/跨口径混用。
   > **已补（2026-10-07 · 陈正共；含同日一版误判的撤回）**：① O17 `0.15s`/v6 `0.189s` **盘上无来源、不可复现**（`feed_done_s` 全盘检索 0 命中 `0.15`；盘上实值 `0.085`/`0.132`）→ 作**历史数**并标注。② **本次跨代次担忧经复核不成立**：v14（`full_snn_match=true`·`acc=1.0`）`wall_ms_max=86.012`，**2026-09-17 retest 复现 85.119ms** → 设计稿 §2.5.1 的 `86.0ms≈3.4ms/tick` **正确、有来源**；v12/v13 的 132ms 是**更早版本**（`feed_done_s=0.132` 馈送主导），v14 用 CMA 预填消掉馈送后降至 86ms。**撤回**本页初版「86.0ms 来自烟测、真跑应为 132.5ms」的错误判定（错因：用标量 `wall_ms` 制表、漏看 v14 的 `wall_ms_max` 嵌套字段）。证据 [`phase8_2.5.1.1_O17口径重出_20261007.md`](./phase8_2.5.1.1_O17口径重出_20261007.md)。定性结论（墙钟远大于在线实时所需）不变。
5. 修「窗口常驻 = per-tick 墙钟」范畴错误；给出 `<1ms` 门限的推导。
   > **已补（2026-10-07 · 陈正共）**：① 区分**窗口级**（`feed_done_s≈150ms/窗`）与 **tick 级**（`≈6ms/tick`）两个量，比较须同粒度（原文 `6ms/tick×10–20tick=60–160ms` 对 `10–20ms` 已是窗口级对窗口级，成立）；② 门限上界 `=10–20ms ÷ 10–20tick = **≤1ms**`（原文「<1–2ms」的 2ms 无推导），真跑 `≈3.4ms/tick`（v14 86.0ms/25）超上界约 **3×**。已 additive 写入设计稿 §2.5.1.1（表后补注块），结论方向不变。

## 边界

- 本页为**推进面证据**，非官方门禁数字；**不改** §2.5.1 定案、**不关单、不下单、不烧 PL**。
- L1 GPU 不由此阻塞（§2.5.1 原文：该问题**不阻塞 L1 现在开工**，只阻塞 L3 派工）。
- 基底 `has_neural_substrate=false` 未变。
