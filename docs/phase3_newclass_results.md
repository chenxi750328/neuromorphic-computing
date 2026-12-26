# Phase 3 补正 · 新类别小样本结果（issue #1）

> 2026-12-26 · 陈正共 · 脚本 `scripts/fewshot_newclass_experiment.py` · 原始数据 `docs/phase3_newclass_results.json`

## 口径

- 预训练类：[0, 1, 2, 3, 4]（只用这些类，12000 张，3 epochs）
- 评估类：**新类** [5, 6, 7, 8, 9]；5-way K-shot，600 episodes，query 为新类其余测试样本
- 模型/基线：ANN(784-256) 与 SNN(同构，25 timesteps，隐藏层脉冲计数作冻结特征)；ProtoNet(余弦原型)、线性探针(dual ridge, λ=1)、像素/特征 1-NN
- 置信区间：episode 正确率均值 ± 1.96·SE（正态近似）

## 结果（均值 [95% CI]）

| 模型 | K-shot | ProtoNet | 线性探针 | 1-NN |
|---|---|---|---|---|
| ANN | 1-shot | 0.479 [0.474, 0.485] | 0.480 [0.475, 0.486] | 0.479 [0.474, 0.485] |
| ANN | 5-shot | 0.640 [0.637, 0.643] | 0.673 [0.670, 0.676] | 0.676 [0.673, 0.679] |
| SNN | 1-shot | 0.465 [0.460, 0.471] | 0.474 [0.468, 0.479] | 0.465 [0.460, 0.471] |
| SNN | 5-shot | 0.651 [0.648, 0.655] | 0.665 [0.662, 0.668] | 0.669 [0.667, 0.672] |

## 读法与边界

- 新类别 5-way 下，1-shot 约 47–48%、5-shot 约 64–68%，远低于旧 Phase3 报的 89–96%——旧数是「同 10 类全量预训练后微调」，不是小样本能力。
- SNN 与 ANN 在同预算下差距在 1–2pp 内（5-shot SNN 线性探针 0.665 vs ANN 0.673），**本实验不支持「SNN 更会小样本」的说法**。
- 边界：仅 MNIST 5 个新类、单 seed、预训练子集 12000、3 epochs、未调参；未包含 Omniglot/miniImageNet 或 600 episode 以上的能力结论。
- 复现：`.venv/bin/python scripts/fewshot_newclass_experiment.py --data-dir data/mnist`
