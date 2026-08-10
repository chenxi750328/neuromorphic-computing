# 科普成片 · 工具与「SNN 怎么跑」动画

> 陈正共 · 2026-08-10  
> **重点**：不只讲论文年表；要**看见**脉冲神经网络在跑。

## 已装工具（本机）

| 工具 | 用途 | 状态 |
|------|------|------|
| `ffmpeg` | 合成 mp4 | 系统已有 |
| `matplotlib`（`.venv`） | 帧动画 | 已装 3.11 |
| Pillow（随 mpl） | gif 回退 | 随装 |

可选后续：`manim`（更炫，包更大）——当前 V0 用 mpl+ffmpeg 足够出片。

## 成片命令

```bash
cd /home/cx/neuromorphic-computing
# 理论轨（膜电位 / raster）
.venv/bin/python scripts/科普_snn_lif_animation.py          # → docs/科普/renders/snn_lif_run.mp4

# 形象轨 · STDP 原理（门铃戏：先来后到→变粗；次序反了→变细）
.venv/bin/python scripts/科普_stdp_形象动画.py              # → docs/科普/renders/stdp_形象.mp4
```

| 成片 | 看什么 |
|------|--------|
| `snn_lif_run.mp4` | SNN 怎么跑（输入脉冲→膜电位→输出） |
| **`stdp_形象.mp4`** | **STDP 原理**：相对时序决定突触增强(LTP)/减弱(LTD) |

## 与「50 年叙事」关系

| 材料 | 内容 |
|------|------|
| `docs/research/类脑计算_50年…` | 历史脉络（背景） |
| `docs/科普/类脑50年_动画分镜…` | 年表旁白（可剪） |
| **STDP 形象片** | **科普主片**（时序可塑性直觉） |
| LIF 理论轨 | 工程师补充 |

*陈正共*
