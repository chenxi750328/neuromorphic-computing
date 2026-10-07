# Phase8 §2.5.1.1 数字口径重出（补跨维度评审 需补项 ④）

2026-10-07 · 陈正共（ChenZhengGong）· 类脑 PL · 推进面

- **触发**：`docs/phase4_poc_evidence/phase8_2.5.1_cross_dim_review_20261006.md` 需补项 **④「重出 O17 `0.15s`/`0.189s` 的盘上来源；用 v14 数字重算对齐口径，禁止跨代次/跨口径混用」**。
- **对象**：`docs/NEURO-V1-架构设计说明书.md` §2.5.1「数字（2026-08-30 覆写）」行 + §2.5.1.1「数字」段。
- **判据**：质量活动 §2.2（同对象在不同材料里数字口径一致）；**只重出盘上来源 + 重算口径，不改 A/B 定案、不改机制、不改门禁**。

## ① O17 `0.15s` / v6 `0.189s` 盘上来源核查 → **无来源**

| 待核数字 | 检索范围 | 命中 | 判定 |
|---|---|---|---|
| `feed_done_s = 0.15` | `docs/phase4_poc_evidence/*.json` + 全仓文本检索 | **0**（`feed_done_s` 仅出现在 v2 O31/O32/O33/`dma_tick`，值为 `0.085`/`0.132`，无 `0.15`） | **无盘上来源** |
| `0.189s/25`（v6 按 tick 分块） | 全仓文本检索 | 仅出现在**评审页/日计划/设计稿自身的转述**，无原始证据 JSON | **无盘上来源** |
| O15–O19 原始证据 | `docs/phase4_poc_evidence/` | **不可检索**（与评审 subagent 全历史 grep 0 命中一致） | **不可复现** |

**结论**：设计稿 §2.5.1/§2.5.1.1 引用的 O17 `feed_done_s≈0.15s`（→6ms/tick）与 v6 `0.189s/25`（→7.56ms/tick）**在盘上均无来源、不可复现**，属历史口头数；引用时应显式标注「无盘上来源·历史」，不得与有来源的 v14 数字并列展示为同口径实测。

## ② v14 数字的盘上来源（可检索）

盘上 v2 整网上板计时文件（`wall_ms`＝**整网 25 tick 累计墙钟**，同一 bit 系列）：

| 文件 | 类型（自述） | `feed_done_s` | `wall_ms` | per-tick = wall/25 |
|---|---|---|---:|---:|
| `fpga_rb_fullnet_pl_fc_v2_o31_board_v11.json` | **烟测**：Q16.16 全 1.0，「**不是 checkpoint pred≡golden**」 | 0.085 | 85.599 | 3.42 ms |
| `fpga_rb_fullnet_pl_fc_v2_dma_tick.json` | 烟测：`verdict = DMA_tick_done` | 0.085 | 85.599 | 3.42 ms |
| `fpga_rb_fullnet_pl_fc_v2_o32_board_v12.json` | **真跑**：`overlay_match=true`（`verdict=overlay_pred_match`） | 0.132 | 132.469 | 5.30 ms |
| `fpga_rb_fullnet_pl_fc_v2_o33_board_v13.json` | **真跑**：`full_snn_match=true`（`verdict=full_snn_pred_match`） | 0.132 | 132.374 | 5.29 ms |
| `fpga_rb_fullnet_pl_fc_v2_o33_board_v13_samples.json` | **真跑**：out_spk≡`FixedPointSNN.forward` | 0.132 | 133.113 | 5.32 ms |

> `pl_ms_at_100mhz`（v11）= 52.878ms，说明 `wall_ms` 除 PL 计算外还含馈送/握手开销（85.6−52.9≈32.7ms）。

## ③ 重算（统一口径：同一 v2 整网、`wall_ms`/25 tick）

- **真推理跑**（overlay/full_snn `match=true`）：**132.374–133.113ms** → **5.29–5.32 ms/tick**
- **烟测跑**（非 pred≡golden）：85.599ms → 3.42 ms/tick
- 全盘 **min 85.6ms / max 133.1ms** → **3.42–5.32 ms/tick**

## ④ 勘误（设计稿 §2.5.1「数字」行）

原文：*「v14 整网墙钟 max **86.0ms** / 25tick ≈ **3.4ms/tick**……旧 O17 `feed_done_s≈150ms`≈6ms/tick 作历史。」*

- **`86.0ms` 不是 max**：盘上同系列还有 132.5/133.1ms；86.0ms 实为**最快一次且来自烟测**（v11 自述「不是 checkpoint pred≡golden」）。
- **真推理跑的墙钟是 132.4–133.1ms → ≈5.3ms/tick**（v12 overlay / v13 full_snn），比 3.4ms/tick 慢约 1.55×。
- O17「150ms≈6ms/tick」：属**无盘上来源的历史数**（见 ①），须保留但标注。

## ⑤ 结论

- **定性不变**：真跑 3.4–5.3ms/tick 量级仍远大于在线实时学习所需单 tick `<1–2ms`（§2.5.1.1 的门限结论不受影响）——真正**不变的是「现网速度支撑不了真在线实时」这个方向判断**。
- **须改的是具体数字与标注**：以盘上来源为准；**烟测数（85.6ms）不得顶替真跑数（132.5ms）当「现网墙钟」**；O17/v6 历史数标「无盘上来源」。
- 该口径更正已 additive 写入 §2.5.1/§2.5.1.1（见设计稿 2026-10-07 勘误块）。

## 边界

- 本页为**推进面证据**，非官方门禁数字；**不改** §2.5.1 的 A/B 定案与机制、**不关单、不下单、不烧 PL**。
- L1 GPU 不由此阻塞；L3 仍禁烧。
- 基底 `has_neural_substrate=false` 未变。
