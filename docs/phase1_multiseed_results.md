# Phase 1 · 3-seed 复核结果（issue #3）

> 2026-12-26 · 陈正共 · 脚本 `scripts/train_mnist_ann.py` / `train_mnist_snn.py` · 原始数据 `docs/phase1_multiseed_results.json`

## 口径

- MNIST；每 seed 从训练集随机取 12000 张训练，5000 张划验证、测试集只在训练结束评一次（不逐 epoch 看测试集）。
- 10 epochs，CPU，seed 0/1/2；训练脚本已把验证集划出（默认 val-size=5000）。
- 注：旧 Phase1 基线（ANN 98.10% / SNN 96.97%）是**全量 60k、单 seed**；本表 12000 子集子集口径，数会偏低，只用于给出多 seed 方差。

## 结果

| 模型 | seed 0 | seed 1 | seed 2 | 均值 ± 标准差 |
|---|---|---|---|---|
| ANN | 0.9580 | 0.9578 | 0.9545 | 0.9568 ± 0.0020 |
| SNN | 0.9537 | 0.9505 | 0.9454 | 0.9499 ± 0.0042 |

**读法**：ANN 3 seed 均值 0.9568（std 0.0020），SNN 0.9499（std 0.0042）；SNN 比 ANN 低约 0.7pp，seed 间波动 <0.5pp。旧单 seed 全量数（ANN 98.10/SNN 96.97）量级一致，但正式报告应带 seed 数。

## 复现

```bash
.venv/bin/python scripts/train_mnist_snn.py --seed 0 --epochs 10 --train-samples 12000 --val-size 5000 --device cpu --data-dir data/mnist
.venv/bin/python scripts/train_mnist_ann.py --seed 0 --epochs 10 --train-samples 12000 --val-size 5000 --device cpu --data-dir data/mnist
```
