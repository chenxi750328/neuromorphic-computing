#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 3 补正 · 新类别小样本（issue #1）：0–4 预训练 → 5–9 上 5-way K-shot 评估。

口径：
- 预训练：只在 0–4 上训练（ANN / SNN 各一个），不看 5–9。
- 评估：5 个新类（5–9）上抽 600 个 episode，每个 episode 每类 K 张 support，
  其余新类样本作 query；报均值与 95% 置信区间（正态近似）。
- 基线：ProtoNet（support 类原型余弦最近）、线性探针（support 上对冻结特征做
  最小二乘岭回归，dual form）、原始像素最近邻；ANN 与 SNN 同口径对比。
- 这不是旧 Phase3「全量预训练 + 微调」实验，旧实验只衡量微调损伤，见
  docs/phase3_fewshot_results.md 顶部更正说明。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import snntorch as snn

ROOT = Path(__file__).resolve().parents[1]


class MnistAnn(nn.Module):
    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x.view(x.size(0), -1))))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.fc1(x.view(x.size(0), -1)))


class MnistSNN(nn.Module):
    def __init__(self, hidden: int = 256, beta: float = 0.9) -> None:
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden)
        self.lif1 = snn.Leaky(beta=beta)
        self.fc2 = nn.Linear(hidden, 10)
        self.lif2 = snn.Leaky(beta=beta)

    def forward(self, x: torch.Tensor, timesteps: int) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        rec = []
        for _ in range(timesteps):
            spk1, mem1 = self.lif1(self.fc1(x), mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            rec.append(spk2)
        return torch.stack(rec)

    @torch.no_grad()
    def features(self, x: torch.Tensor, timesteps: int) -> torch.Tensor:
        """隐藏层脉冲计数（256 维）作为冻结特征。"""
        x = x.view(x.size(0), -1)
        mem1 = self.lif1.init_leaky()
        counts = torch.zeros(x.size(0), self.fc1.out_features, device=x.device)
        for _ in range(timesteps):
            spk1, mem1 = self.lif1(self.fc1(x), mem1)
            counts += spk1
        return counts


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_mnist(data_dir: Path) -> tuple[datasets.MNIST, datasets.MNIST]:
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    tr = datasets.MNIST(str(data_dir), train=True, download=True, transform=tfm)
    te = datasets.MNIST(str(data_dir), train=False, download=True, transform=tfm)
    return tr, te


def pick_indices(targets: torch.Tensor, classes: list[int], limit: int, seed: int) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    idx = torch.tensor([i for i, y in enumerate(targets.tolist()) if int(y) in classes], dtype=torch.long)
    perm = idx[torch.randperm(len(idx), generator=g)]
    return perm[: min(limit, len(perm))].tolist()


def train_model(model: nn.Module, loader: DataLoader, epochs: int, device: torch.device,
                timesteps: int | None, lr: float = 1e-3) -> None:
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        loss_sum = 0.0
        n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x, timesteps).sum(dim=0) if timesteps else model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * y.size(0)
            n += y.size(0)
        print(f"  epoch {ep}/{epochs} loss={loss_sum / max(n, 1):.4f} ({time.perf_counter() - t0:.1f}s)", flush=True)


@torch.no_grad()
def extract_features(model: nn.Module, ds: datasets.MNIST, idx: list[int],
                     device: torch.device, timesteps: int | None, batch: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(Subset(ds, idx), batch_size=batch, shuffle=False)
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device)
        f = model.features(x, timesteps) if timesteps else model.features(x)
        feats.append(f.cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def l2norm(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def prototypenet_acc(support_f: torch.Tensor, support_y: torch.Tensor,
                     query_f: torch.Tensor, query_y: torch.Tensor) -> float:
    proto = torch.stack([support_f[support_y == c].mean(dim=0) for c in support_y.unique()])
    sim = l2norm(query_f) @ l2norm(proto).T
    pred = support_y.unique()[sim.argmax(dim=1)]
    return (pred == query_y).float().mean().item()


def ridge_probe_acc(support_f: torch.Tensor, support_y: torch.Tensor,
                    query_f: torch.Tensor, query_y: torch.Tensor,
                    lam: float = 1.0) -> float:
    classes = support_y.unique(sorted=True)
    y_onehot = torch.zeros(support_f.size(0), len(classes))
    for j, c in enumerate(classes):
        y_onehot[:, j] = (support_y == c).float()
    sf = l2norm(support_f)
    qf = l2norm(query_f)
    # dual ridge: alpha = (K + lam I)^-1 Y
    K = sf @ sf.T
    alpha = torch.linalg.solve(K + lam * torch.eye(K.size(0)), y_onehot)
    scores = qf @ sf.T @ alpha
    pred = classes[scores.argmax(dim=1)]
    return (pred == query_y).float().mean().item()


def nearest_neighbor_acc(support_f: torch.Tensor, support_y: torch.Tensor,
                         query_f: torch.Tensor, query_y: torch.Tensor) -> float:
    sim = l2norm(query_f) @ l2norm(support_f).T
    pred = support_y[sim.argmax(dim=1)]
    return (pred == query_y).float().mean().item()


def run_episodes(feats: torch.Tensor, labels: torch.Tensor, k_shot: int,
                 episodes: int, seed: int) -> dict:
    classes = labels.unique(sorted=True).tolist()
    per_class = {c: torch.where(labels == c)[0] for c in classes}
    g = torch.Generator().manual_seed(seed)
    accs = {"protonet": [], "ridge": [], "1nn": []}
    for _ in range(episodes):
        sup_idx, qry_idx = [], []
        for c in classes:
            pool = per_class[c]
            perm = pool[torch.randperm(len(pool), generator=g)]
            sup_idx.append(perm[:k_shot])
            qry_idx.append(perm[k_shot:])
        si = torch.cat(sup_idx)
        qi = torch.cat(qry_idx)
        sf, sy = feats[si], labels[si]
        qf, qy = feats[qi], labels[qi]
        accs["protonet"].append(prototypenet_acc(sf, sy, qf, qy))
        accs["ridge"].append(ridge_probe_acc(sf, sy, qf, qy))
        accs["1nn"].append(nearest_neighbor_acc(sf, sy, qf, qy))
    out = {}
    for name, vals in accs.items():
        n = len(vals)
        m = sum(vals) / n
        var = sum((v - m) ** 2 for v in vals) / max(n - 1, 1)
        se = math.sqrt(var / n)
        out[name] = {
            "mean": round(m, 4),
            "std": round(math.sqrt(var), 4),
            "ci95": [round(m - 1.96 * se, 4), round(m + 1.96 * se, 4)],
            "n": n,
        }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="新类别小样本实验（issue #1）")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "mnist")
    p.add_argument("--out-dir", type=Path, default=ROOT / "docs")
    p.add_argument("--pretrain-classes", default="0,1,2,3,4")
    p.add_argument("--test-classes", default="5,6,7,8,9")
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--k-shots", default="1,5")
    p.add_argument("--pretrain-samples", type=int, default=12000)
    p.add_argument("--pretrain-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--timesteps", type=int, default=25)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    pre_cls = [int(x) for x in args.pretrain_classes.split(",")]
    test_cls = [int(x) for x in args.test_classes.split(",")]
    k_shots = [int(x) for x in args.k_shots.split(",")]
    set_seed(args.seed)
    tr, te = load_mnist(args.data_dir)

    tr_idx = pick_indices(tr.targets, pre_cls, args.pretrain_samples, args.seed)
    te_idx = pick_indices(te.targets, test_cls, 10 ** 9, args.seed)
    loader = DataLoader(Subset(tr, tr_idx), batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    print(f"pretrain samples={len(tr_idx)} classes={pre_cls}; eval test samples={len(te_idx)} classes={test_cls}", flush=True)

    results: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "protocol": {
            "pretrain_classes": pre_cls,
            "test_classes": test_cls,
            "pretrain_samples": len(tr_idx),
            "pretrain_epochs": args.pretrain_epochs,
            "episodes": args.episodes,
            "timesteps": args.timesteps,
            "hidden": args.hidden,
        },
        "models": {},
    }

    for name, model, ts in (
        ("ann", MnistAnn(hidden=args.hidden), None),
        ("snn", MnistSNN(hidden=args.hidden), args.timesteps),
    ):
        print(f"== training {name} on pretrain classes", flush=True)
        set_seed(args.seed)
        train_model(model, loader, args.pretrain_epochs, device, ts)
        feats, labels = extract_features(model, te, te_idx, device, ts)
        model_res = {}
        for k in k_shots:
            ep = run_episodes(feats, labels, k, args.episodes, args.seed + k)
            model_res[f"{k}-shot"] = ep
            print(f"{name} 5-way {k}-shot: " + ", ".join(
                f"{m}={v['mean']:.3f}[{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}]"
                for m, v in ep.items()), flush=True)
        results["models"][name] = model_res

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jp = args.out_dir / "phase3_newclass_results.json"
    jp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", jp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
