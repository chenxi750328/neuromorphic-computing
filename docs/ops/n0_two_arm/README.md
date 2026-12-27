# N0 真实 20 条事实 · 两方案并行实现与同预算复跑（TSK-DEL-1147）

> 执行总裁裁决 `TSK-DEC-1041` 选项 C：两方案（三层拆开 vs 存算一体）并行实现 + N0 真实 20 条事实同预算复跑。
> 上级：`docs/ops/N0_缺口对比_需求分解与对比判据_V0.md`（M1–M6 判据）、`docs/ops/N0_两方案对比_*`（TSK-DEL-1145 最小实验）。

## 是什么 / 不是什么

- **是**：两臂 + 无记忆循环基线的**实验取证件**（本目录新增文件，自包含），用来在真实 20 条事实上按 M1–M6 同口径报读数。
- **不是**：`chendong/` 产线实现。未改 `chendong/scripts/*`、未改 B1–B15、未改 `chendong/data/exam-facts-v0.jsonl`（20 条基线只读）。
- 两臂实现属新增实验件；若要把这两臂落进产线（B1–B15 / `chendong/scripts`），按席位红线由开发席接手（架构席只做接口与取证）。

## 文件

| 文件 | 说明 |
|---|---|
| `n0_two_arm_impl.py` | 共享输入层（位置编码，IF-1 最小实现）、方案甲（三层拆开）、方案乙（存算一体）、基线（无记忆循环前馈）、考卷构造、M1–M6 度量、训练 |
| `n0_two_arm_rerun.py` | 复跑入口（3 臂 × 种子 0/1/2，输出 JSON） |
| `n0_two_arm_rerun_result.json` | 复跑读数（含 `meta.budget` 四格、逐种子、汇总） |
| `../N0_两方案并行实现与真实20条复跑_报告_V0.md` | 读数报告（dptest 侧 `reports/evidence/TSK-DEL-1147/` 为权威落点，本目录为同源副本） |

## 口径（对齐 M1–M6）

- 考卷：真实 20 条事实，20 类判定（label 0..19 ↔ 答案字符串一一对应，判对 label 等价答对答案）。
- 同预算四格：epoch=8（每阶段）· 参数：编码器 9960 + 记忆/计算 800 = **10760**（三臂逐格相等）· 训练样本：M1–M4 共用 60（20 净教句 + 40 遮挡教句），M5 每阶段 10 · 种子 [0,1,2]。
- 同数据顺序、同 Adam/学习率/批大小；`torch.set_num_threads(1)` + 固定种子 ⇒ 重跑逐字节一致（已用 `cmp` 验证）。
- **只报读数、不预设胜者、不合成总分。**

## 复现（CPU-only）

```bash
# 先查 GPU（纪律）：python3 /home/cx/dptest/tools/gpu-check.py
cd /home/cx/neuromorphic-computing
.venv/bin/python docs/ops/n0_two_arm/n0_two_arm_rerun.py \
    --out docs/ops/n0_two_arm/n0_two_arm_rerun_result.json
```

约 4 秒（CPU）。结果由固定种子决定；重跑与首次逐字节相同（`cmp` rc=0）。

## 基线完整性（TSK-DEL-1149 · F1/F2 加固）

- 基线：`chendong/data/exam-facts-v0.jsonl` — **20 行**，sha256 `8b66130582344f0027f0056b7d31c781a033e3819dae9e1f5ef6154b3f04e688`。
- `load_facts` 是唯一入口：先算文件 sha256，与代码里**硬编码字面量** `EXPECTED_FACTS_SHA256` 比对（不读结果 JSON / README / 任何可变文件）；不匹配 ⇒ stderr 打印「sha256 不匹配: 实际 … / 期望 …」并以 **rc=2 拒跑**；没有 `--no-verify-facts` 之类跳过开关。
- 入库件同值：结果 JSON `meta.facts.sha256`（以及 `meta.facts.expected_sha256`）= 上式；`meta.facts.n` = 20。
- 第三方复算（不依赖本仓代码）：
  ```bash
  sha256sum chendong/data/exam-facts-v0.jsonl
  # 应得 8b66130582344f0027f0056b7d31c781a033e3819dae9e1f5ef6154b3f04e688  chendong/data/exam-facts-v0.jsonl
  ```
- git 跟踪：基线被 `.gitignore:11` 的 `data/` 忽略，已按本仓既有惯例 `git add -f` 入库（仓内已有 30 个同类先例）；跟踪后 `git diff -- chendong/data/exam-facts-v0.jsonl` 恢复判别力（改 1 字节 ⇒ 非 0 行；未跟踪时恒 0 行 = 空判据）。
