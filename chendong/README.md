# 陈东 · 独立栈

**主入口 = 看板对话框**（不是 Cursor IDE，不是文件夹）

```bash
bash /home/cx/neuromorphic-computing/chendong/scripts/start-chendong-board.sh
```

浏览器：**http://127.0.0.1:28767/** → Server 须为 **ChendongBoard/1.0**

> **不要用 18767**：Windows 上常被 `python -m http.server` 占用，浏览器会看到**文件目录**。

## 若看到文件目录

说明启动错了。不要：

- 在 Cursor/浏览器里打开 `chendong/` 文件夹
- `python3 -m http.server 18767`

必须用启动脚本（若脚本仍缺：先 `observe` / L0 机判，看板后补）。

## 现状（2026-09-16 找回）

本文件曾丢失，按 `ep-observe-20260722T073502Z` 摘录 + 现网口径补回：

- 流水线能写 episode；**不含神经基底**
- L0 机判绑旧 episode，不靠本文件临场编答案
- `learn_cycle` 已钉（默认无 LLM）；老师渠**代问已接**（`--teacher-prompt` → `scripts/chendong_ask_teacher.py`，只记摘要不记正文）。老师 ≠ 主体
- 老师渠**不写死单路**：Strata QW flash next（`:8080`）与 ollama QW 27B（`:11434`）谁可用用谁，见 `scripts/chendong_teacher_route.py`
- **终局主体 27B 量级**（2026-09-17）；过程可先小；4090 训推一体。老师渠的模型 ≠ 已有主体网

见 `docs/交付声明_本交付不含神经基底_V0.md`。
