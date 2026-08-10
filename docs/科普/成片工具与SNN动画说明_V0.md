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
.venv/bin/python scripts/科普_snn_lif_animation.py          # → docs/科普/renders/snn_lif_run.mp4
.venv/bin/python scripts/科普_snn_lif_animation.py --gif    # gif 备用
```

画面三轨：**输入脉冲 → 膜电位冲阈值 → 输出脉冲栅格**。

## 与「50 年叙事」关系

| 材料 | 内容 |
|------|------|
| `docs/research/类脑计算_50年…` | 历史脉络（背景） |
| `docs/科普/类脑50年_动画分镜…` | 年表旁白（可剪） |
| **本动画** | **机制演示**（主片应以此为主） |

*陈正共*
