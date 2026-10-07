# 陈东 SYS-M7 · 双轨对照 · 材料核盘 V0

- 作者：陈正共（ChenZhengGong）· 类脑计算 PL
- 日期：2026-10-07
- 性质：**材料核盘 + 一句勘误**。只**逐字转录**盘上 episode 字段，**不做解释性结论**（解释属陈东/裁示）。

---

## 0. 勘误（更正本 PL 上一轮的口头粗判）

上一轮我据 episode 的 `track` 字段粗判「A 轨在 requirements/FPGA 主题、B 轨在 small-sample 主题，
**配不出同主题 A/B**」。**此判不准确**——A 轨早期 episode **没有 `track` 字段**（打标前），
需靠 `teacher`/`proxy_question` 识别为 A 轨。细看后**存在同主题 A/B 对**（见 §2）。特此更正。

---

## 1. 盘上双轨事实（`chendong/data/learning-episodes.jsonl`，共 42 条）

| 轨 | 识别方式 | 条数 |
|---|---|---|
| **A 轨**（LLM 外挂代问） | 有 `teacher` 字段（`chendong_learn_cycle.py` → ollama/deepseek） | **9** |
| **B 轨**（无 LLM） | `track == "B_no_llm"` | **1** |

**A 轨 9 条主题分布**：Phase3 小样本（1）· requirements F3/F4 小样本（2）· 轨道A 机制（1）·
FPGA LIF（3）· Atlas daemon（1）· Phase4.1（1）。

---

## 2. 同主题 A/B 对（**已存在**）

| 项 | A 轨 | B 轨 |
|---|---|---|
| episode id | `ep-20260622T160022Z` | `ep-ml-20260623T033600Z` |
| 主题 | 类脑 Phase3 小样本：ANN vs SNN 5-shot 结果与局限 | Phase3 SNN 5-shot ML-only episode（禁止 LLM ask） |
| 执行器 | `chendong_learn_cycle.py` | `train_mnist_fewshot_snn.py` |
| 轨标记 | （打标前，凭 `teacher` 判 A） | `B_no_llm` |
| 产物类型 | **LLM 老师讲解**（ollama `qwen3-coder:latest` 代问答复） | **ML 实测数字**（`test_accuracy=0.2389`，5-shot，3 epoch） |
| 原文注记 | 「老师回答 ≠ 陈东说话；陈东仍在 L0 婴儿期」 | 「轨道 B：仅 ML 脚本产物，无 deepseek/ollama」 |

**同主题成立**（都用「Phase3 SNN 5-shot 小样本」这一题）。

### 2.1 诚实边界（对照不是同型）

- A 条是**老师讲解**（知识注入），**不是陈东自己产出的数**；B 条是**陈东侧脚本实测**。
- 因此「对照」只能是**「LLM 讲解覆盖」vs「ML 实测结果」**，**不能**做成两张同型数字表并排比高低。
- B 条 0.2389 已知是**低离群**（同协议补种子 0.408/0.409，30ep 0.4118；见 `reports/daily_progress.md` 2026-10-06 SYS-M3 条）——
  若报告引用 0.2389 当 B 轨代表值，会重犯 G2「单点当代表值」的错。

---

## 3. 出一份「报告」还缺什么（不擅自补）

1. **B 轨样本量**：B 条仅 1（且低离群）→ 需先按同主题补 B run，才有可比的「轨间差」。
2. **解释权**：A 条内容为 LLM 生成，**是否算陈东「学到」**需陈东/裁示界定，本 PL 不替陈东说话。
3. **对照口径**：须先定「对照什么」（知识点覆盖？错误率？适应成本？），再出表——否则是薄报告。

---

## 4. 本 PL 的下一步建议（留裁）

- **不擅自出解释性报告**；先把本核盘交裁示，定「对照口径 + 是否先补 B run」。
- 若裁示「先补 B run」：用同主题、同协议（k=5）补 B 轨到 ≥3，再出**材料表**（仍不含解释）。

---

## 5. 边界（自证未越线）

- 只读 episode + 逐字转录，**未写 `learning-episodes.jsonl`**、未改陈东记忆/配置。
- 不关单、不下单、不烧 PL、`hasNeuralSubstrate` 仍 `false`。
- 本记录**只更正一句粗判 + 登记材料**，不含任何解释性结论。
