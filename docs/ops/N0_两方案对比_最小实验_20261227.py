#!/usr/bin/env python3
"""N0 两方案对比 · 最小实验（TSK-DEL-1145）

方案甲 = 三层拆开：输入层(位置编码) -> 记忆层(原型库 + 吸引子联想召回) -> 决策层(读出头 WTA/早停)
方案乙 = 存算一体：输入层(同一位置编码) -> 同一张网(W) 的动力学演化 -> 读出头(B10 投影)
无记忆循环基线 = 输入层 -> 单次前馈(同参数量) -> 读出头

同考卷 / 同种子集 / 同预算（epoch、参数、训练样本、种子）；只报读数，不判胜者。
只用本文件 + 固定随机种子即可复现：
    .venv/bin/python docs/ops/N0_两方案对比_最小实验_20261227.py --out docs/ops/N0_两方案对比_最小实验结果_20261227.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ENTITIES = list("猫狗鸟鱼虎兔马牛羊鼠龙蛇猴鸡猪鹅鹿狼熊鹰")
EXTRA = ["吃", "它", "什", "么", "<MASK>", "<PAD>"]
TOKENS = ENTITIES + EXTRA
T2I = {t: i for i, t in enumerate(TOKENS)}

D = 20            # 隐维 / 类数（N0 是 64 维 / 20 类，这里按最小代理等比缩小）
K = 20            # 原型 / 类别数
LMAX = 4          # 序列最大长度（按位置编码）
EPOCHS = 8        # 每个训练阶段遍数（同 N0 的 8 epoch 口径）
SEEDS = [0, 1, 2]
STEPS = 8         # 乙：动力学步数 / 甲：联想召回步数上限（对应 N0 的 8 拍）
A_ALPHA = 0.2     # 甲：记忆层泄漏积分系数
A_STEPS = 2       # 甲：记忆层联想召回步数（达到 8 拍上限前早停，见 stop_steps）
LR = 0.02
BATCH = 128


# ---------------- 考卷 ----------------
def word_order_pairs():
    """词序敏感句对：同字不同序（x吃y / y吃x），用于 M3（不设训练目标，只探测表示）。"""
    rows = []
    for i, x in enumerate(ENTITIES):
        for j, y in enumerate(ENTITIES):
            if i == j:
                continue
            rows.append(([x, "吃", y], i, [y, "吃", x]))
    return rows


def coref_pairs():
    """双句指代（M4）：s1 给事实（x吃y），s2 用「它」问吃什么，答案=y。"""
    rows = []
    for i, x in enumerate(ENTITIES):
        for j, y in enumerate(ENTITIES):
            if i == j:
                continue
            rows.append(([x, "吃", y], ["它", "吃", "什", "么"], j))
    return rows


def prototypes():
    out = []
    for k in range(K):
        rng = random.Random(1000 + k)
        out.append(rng.sample(ENTITIES, 4))
    return out


def split_det(items, n_test=80, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    te = set(idx[:n_test])
    return ([it for i, it in enumerate(items) if i not in te],
            [it for i, it in enumerate(items) if i in te])


def build_data():
    w_items = word_order_pairs()
    w_tr, w_te = split_det(w_items, 80, seed=0)
    c_items = coref_pairs()
    c_tr, c_te = split_det(c_items, 80, seed=0)
    protos = prototypes()
    # 原型补全（M1）：训练用 mask 位置 0/1；测试用 2/3（留出）+ 2 遮挡 + 1 字加噪
    p_tr, p_te1, p_te2, p_noise = [], [], [], []
    for k, p in enumerate(protos):
        for pos in (0, 1):
            p_tr.append(([("<MASK>" if i == pos else t) for i, t in enumerate(p)], k))
        for pos in (2, 3):
            p_te1.append(([("<MASK>" if i == pos else t) for i, t in enumerate(p)], k))
        p_te2.append(([("<MASK>" if i in (0, 2) else t) for i, t in enumerate(p)], k))
        rng = random.Random(9000 + k)
        wrong = rng.choice([e for e in ENTITIES if e not in p])
        q = list(p); q[1] = wrong
        p_noise.append((q, k))
    return dict(w_tr=w_tr, w_te=w_te, c_tr=c_tr, c_te=c_te, p_tr=p_tr,
                p_te1=p_te1, p_te2=p_te2, p_noise=p_noise, protos=protos)


# ---------------- 共享输入层（位置编码，保留词序） ----------------
class PosEncoder(nn.Module):
    def __init__(self, vocab=len(TOKENS), d=D, lmax=LMAX, use_pos=True):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.lmax = lmax
        self.use_pos = use_pos
        self.W = nn.Parameter(torch.randn(lmax, d, d) * 0.05) if use_pos else None

    def forward(self, ids):
        B, L = ids.shape
        if L < self.lmax:
            pad = torch.full((B, self.lmax - L), T2I["<PAD>"], dtype=torch.long, device=ids.device)
            ids = torch.cat([ids, pad], dim=1)
        x = self.emb(ids)
        if not self.use_pos:
            return x.sum(dim=1)  # 词袋基线：与字序无关
        h = torch.zeros(B, self.emb.embedding_dim, device=ids.device)
        for i in range(self.lmax):
            h = h + x[:, i] @ self.W[i].T
        return h


def to_ids(seqs):
    return torch.tensor([[T2I[t] for t in s] for s in seqs], dtype=torch.long)


# ---------------- 方案甲：三层拆开 ----------------
class SchemeA(nn.Module):
    """输入层 -> 记忆层(原型库 P + 吸引子联想召回) -> 决策层(读出头 R 竞争/早停)."""
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.P = nn.Parameter(torch.randn(K, D) * 0.1)  # 记忆层：原型库（模式存储）
        self.R = nn.Parameter(torch.randn(K, D) * 0.1)  # 决策层：读出头（K 类池）

    def memory(self, h, steps=A_STEPS):
        q = h
        for _ in range(steps):
            a = F.softmax(q @ self.P.T, dim=-1)
            q = (1 - A_ALPHA) * q + A_ALPHA * (a @ self.P)
        return q

    def forward(self, ids, ctx=None):
        h = self.enc(ids)
        if ctx is not None:
            h = h + ctx
        q = self.memory(h)
        return q @ self.R.T, h

    def state(self, ids):
        return self.memory(self.enc(ids))

    def context(self, ids):
        # 显式跨句接口（IF-4 最小实现）：上句句末的输入层表示，句首与下句表示相加
        return self.enc(ids)

    def old_params(self):
        return {"P_old_rows": self.P[:10].detach().clone()}

    def new_params(self):
        return {"P_new_rows": self.P[10:].detach().clone()}


# ---------------- 方案乙：存算一体 ----------------
class SchemeB(nn.Module):
    """输入层 -> 同一张网(W 动力学演化, 记与算同一批突触) -> 读出头(B10 投影)."""
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.W = nn.Parameter(torch.randn(D, D) * 0.1)  # 同一张网：存储与计算同一批突触
        self.R = nn.Parameter(torch.randn(K, D) * 0.1)  # 读出头：B10 投影

    def forward(self, ids, ctx=None):
        h = self.enc(ids)
        x = h if ctx is None else h + ctx
        drive = h if ctx is None else h + ctx  # 跨句上下文并入驱动（同接口）
        for _ in range(STEPS):
            x = torch.tanh(x @ self.W.T + drive)
        return x @ self.R.T, h

    def state(self, ids):
        h = self.enc(ids)
        x = h
        for _ in range(STEPS):
            x = torch.tanh(x @ self.W.T + h)
        return x

    def context(self, ids):
        return self.enc(ids)

    def old_params(self):
        return {"W": self.W.detach().clone()}

    def new_params(self):
        return {"W": self.W.detach().clone()}


# ---------------- 无记忆循环基线 ----------------
class SchemeBase(nn.Module):
    """输入层 -> 单次前馈(同参数量) -> 读出头；无记忆循环、无动力学."""
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.W1 = nn.Parameter(torch.randn(D, D) * 0.1)
        self.R = nn.Parameter(torch.randn(K, D) * 0.1)

    def forward(self, ids, ctx=None):
        h = self.enc(ids)
        if ctx is not None:
            h = h + ctx
        z = torch.tanh(h @ self.W1.T)
        return z @ self.R.T, h

    def state(self, ids):
        return torch.tanh(self.enc(ids) @ self.W1.T)

    def context(self, ids):
        return self.enc(ids)

    def old_params(self):
        return {"W1": self.W1.detach().clone()}

    def new_params(self):
        return {"W1": self.W1.detach().clone()}


# ---------------- 训练（共用一次：跨句指代 + 原型补全） ----------------
def _batch_loss(model, c_b, p_b):
    loss = 0.0
    if c_b:
        ids1 = to_ids([x[0] for x in c_b])
        ids2 = to_ids([x[1] for x in c_b])
        y = torch.tensor([x[2] for x in c_b], dtype=torch.long)
        ctx = model.context(ids1)
        logits, _ = model(ids2, ctx=ctx)
        loss = loss + F.cross_entropy(logits, y)
    if p_b:
        ids = to_ids([x[0] for x in p_b])
        y = torch.tensor([x[1] for x in p_b], dtype=torch.long)
        logits, _ = model(ids)
        loss = loss + F.cross_entropy(logits, y)
    return loss


def train_multi(model, data, seed, epochs=EPOCHS, lr=LR, batch=BATCH):
    c_tr, p_tr = data["c_tr"], data["p_tr"]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    n = len(c_tr) + len(p_tr)
    for _ in range(epochs):
        order = torch.randperm(n, generator=g).tolist()
        for s in range(0, n, batch):
            chunk = order[s:s + batch]
            c_b = [c_tr[i] for i in chunk if i < len(c_tr)]
            p_b = [p_tr[i - len(c_tr)] for i in chunk if i >= len(c_tr)]
            opt.zero_grad()
            _batch_loss(model, c_b, p_b).backward()
            opt.step()


def train_word_subset(model, w_rows, seed, epochs=EPOCHS, lr=LR, batch=BATCH):
    """M5 时序协议：字序考卷子集（前 10 / 后 10 类）."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    n = len(w_rows)
    for _ in range(epochs):
        order = torch.randperm(n, generator=g).tolist()
        for s in range(0, n, batch):
            b = [w_rows[i] for i in order[s:s + batch]]
            ids = to_ids([x[0] for x in b])
            y = torch.tensor([x[1] for x in b], dtype=torch.long)
            opt.zero_grad()
            logits, _ = model(ids)
            F.cross_entropy(logits, y).backward()
            opt.step()


# ---------------- 度量 ----------------
@torch.no_grad()
def acc_word(model, rows):
    ids = to_ids([x[0] for x in rows])
    logits, _ = model(ids)
    y = torch.tensor([x[1] for x in rows], dtype=torch.long)
    return float((logits.argmax(-1) == y).float().mean())


@torch.no_grad()
def acc_coref(model, rows, with_ctx=True):
    ids2 = to_ids([x[1] for x in rows])
    y = torch.tensor([x[2] for x in rows], dtype=torch.long)
    if with_ctx:
        ctx = model.context(to_ids([x[0] for x in rows]))
        logits, _ = model(ids2, ctx=ctx)
    else:
        logits, _ = model(ids2)
    return float((logits.argmax(-1) == y).float().mean())


@torch.no_grad()
def acc_proto(model, rows):
    ids = to_ids([x[0] for x in rows])
    logits, _ = model(ids)
    y = torch.tensor([x[1] for x in rows], dtype=torch.long)
    return float((logits.argmax(-1) == y).float().mean())


@torch.no_grad()
def margin_stats(model, rows, kind):
    """winner margin（概率空间=停机口径；同时报原始分数空间）."""
    if kind == "coref":
        ids1 = to_ids([x[0] for x in rows]); ids2 = to_ids([x[1] for x in rows])
        logits, _ = model(ids2, ctx=model.context(ids1))
    else:
        logits, _ = model(to_ids([x[0] for x in rows]))
    top2 = logits.topk(2, dim=-1).values
    raw = (top2[:, 0] - top2[:, 1]).tolist()
    p = F.softmax(logits, dim=-1).topk(2, dim=-1).values
    pm = (p[:, 0] - p[:, 1]).tolist()
    raw.sort(); pm.sort()
    q = lambda arr, x: arr[int(x * (len(arr) - 1))]
    return {"median": q(raw, 0.5), "q25": q(raw, 0.25), "q75": q(raw, 0.75),
            "prob_median": q(pm, 0.5), "prob_q25": q(pm, 0.25), "prob_q75": q(pm, 0.75)}


@torch.no_grad()
def stop_steps(model, rows, kind, threshold=0.5):
    """早停步数分布：概率 margin 首次 >= threshold 的步（逐样本）.

    甲：记忆层最多 A_STEPS 步；乙：动力学最多 STEPS 步；基线：单次前馈（1 步，无早停）。
    返回：mean_steps（实际执行步数均值）、stopped_frac（按阈值早停的样本占比）、hist。
    """
    if kind == "coref":
        ids1 = to_ids([x[0] for x in rows]); ids2 = to_ids([x[1] for x in rows])
        ctx = model.context(ids1); h = model.enc(ids2) + ctx
    else:
        h = model.enc(to_ids([x[0] for x in rows]))
    B = h.shape[0]
    steps = torch.zeros(B, dtype=torch.long)
    stopped = torch.zeros(B, dtype=torch.bool)
    if isinstance(model, SchemeA):
        q = h
        for t in range(1, A_STEPS + 1):
            a = F.softmax(q @ model.P.T, dim=-1)
            q = (1 - A_ALPHA) * q + A_ALPHA * (a @ model.P)
            m = F.softmax(q @ model.R.T, dim=-1).topk(2, dim=-1).values
            hit = (m[:, 0] - m[:, 1] >= threshold) & (~stopped)
            steps[hit] = t
            stopped |= hit
        steps[~stopped] = A_STEPS
    elif isinstance(model, SchemeB):
        x = h
        for t in range(1, STEPS + 1):
            x = torch.tanh(x @ model.W.T + h)
            m = F.softmax(x @ model.R.T, dim=-1).topk(2, dim=-1).values
            hit = (m[:, 0] - m[:, 1] >= threshold) & (~stopped)
            steps[hit] = t
            stopped |= hit
        steps[~stopped] = STEPS
    else:
        steps[:] = 1
        stopped[:] = True
    return {"mean_steps": float(steps.float().mean()),
            "median_steps": float(steps.float().median()),
            "stopped_frac": float(stopped.float().mean()),
            "hist": {str(int(k)): int((steps == k).sum()) for k in sorted(set(steps.tolist()))}}


@torch.no_grad()
def word_order_metrics(model, test_rows):
    """M3：同字异序最小对表示距离（含词袋对照）."""
    ids = to_ids([x[0] for x in test_rows]); ids_rev = to_ids([x[2] for x in test_rows])
    h = model.enc(ids); h_rev = model.enc(ids_rev)
    dist = float((1 - F.cosine_similarity(h, h_rev, dim=-1)).mean())
    bow = PosEncoder(use_pos=False)
    bow.emb.load_state_dict(model.enc.emb.state_dict())
    hb = bow(ids); hb_rev = bow(ids_rev)
    dist_bow = float((1 - F.cosine_similarity(hb, hb_rev, dim=-1)).mean())
    return {"rep_dist": dist, "rep_dist_bag": dist_bow}


def linear_probe_acc(feats, y, feats_te, y_te, epochs=200):
    lin = nn.Linear(feats.shape[1], K)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(lin(feats), y).backward()
        opt.step()
    return float((lin(feats_te).argmax(-1) == y_te).float().mean())


def probe_scores(model, w_tr, w_te):
    """M3：冻结表示上的线性探测（词序标签=首字）vs 词袋基线（一热词袋，无位置）."""
    with torch.no_grad():
        f_tr = model.enc(to_ids([x[0] for x in w_tr])); f_te = model.enc(to_ids([x[0] for x in w_te]))
    y_tr = torch.tensor([x[1] for x in w_tr]); y_te = torch.tensor([x[1] for x in w_te])
    probe = linear_probe_acc(f_tr, y_tr, f_te, y_te)

    def bow_features(rows):
        out = torch.zeros(len(rows), len(ENTITIES) + 1)
        for i, r in enumerate(rows):
            for t in r[0]:
                if t in ENTITIES:
                    out[i, ENTITIES.index(t)] = 1.0
                elif t == "吃":
                    out[i, len(ENTITIES)] = 1.0
        return out
    bow = linear_probe_acc(bow_features(w_tr), y_tr, bow_features(w_te), y_te)
    return {"probe_acc": probe, "probe_acc_bag": bow}


@torch.no_grad()
def overlap_stats(model, protos):
    """集合重叠度：原型两两平均余弦。甲用原型库 P 行；乙/基线用各自对完整原型的末态."""
    ids = to_ids(protos)
    if isinstance(model, SchemeA):
        reps = model.P
    else:
        reps = model.state(ids)
    rn = F.normalize(reps, dim=-1)
    sim = rn @ rn.T
    n = sim.shape[0]
    return {"overlap_mean_cos": float((sim.sum() - sim.diag().sum()) / (n * (n - 1)))}


@torch.no_grad()
def dead_proto_rate(model, rows):
    logits, _ = model(to_ids([x[0] for x in rows]))
    preds = logits.argmax(-1).tolist()
    return 1.0 - len(set(preds)) / K


# ---------------- 单种子：M1–M4（共用一次训练） ----------------
def run_seed(seed, data):
    torch.manual_seed(seed)
    a = SchemeA(PosEncoder())
    torch.manual_seed(seed + 100)
    b = SchemeB(PosEncoder())
    torch.manual_seed(seed + 200)
    base = SchemeBase(PosEncoder())
    train_multi(a, data, seed)
    train_multi(b, data, seed + 100)
    train_multi(base, data, seed + 200)
    out = {}
    for name, m in (("A", a), ("B", b), ("BASE", base)):
        r = {
            "M1_proto_mask1": acc_proto(m, data["p_te2"] if False else data["p_te1"]),
            "M1_proto_mask2": acc_proto(m, data["p_te2"]),
            "M1_proto_noise": acc_proto(m, data["p_noise"]),
            "M2_margin_coref": margin_stats(m, data["c_te"], "coref"),
            "M2_margin_proto": margin_stats(m, data["p_te1"], "proto"),
            "M2_steps_coref": stop_steps(m, data["c_te"], "coref"),
            "M2_steps_proto": stop_steps(m, data["p_te1"], "proto"),
            "M4_coref_with": acc_coref(m, data["c_te"], True),
            "M4_coref_without": acc_coref(m, data["c_te"], False),
            "proto_overlap": overlap_stats(m, data["protos"]),
            "dead_proto_rate": dead_proto_rate(m, data["p_te1"]),
        }
        r["M4_delta"] = r["M4_coref_with"] - r["M4_coref_without"]
        r["M3"] = word_order_metrics(m, data["w_te"])
        r["M3"].update(probe_scores(m, data["w_tr"], data["w_te"]))
        out[name] = r
    return out


# ---------------- M5：先教前 10 再教后 10（时序协议，单独一次） ----------------
def run_forgetting_seed(seed, data):
    first = [x for x in data["w_tr"] if x[1] < 10]
    last = [x for x in data["w_tr"] if x[1] >= 10]
    te_first = [x for x in data["w_te"] if x[1] < 10]
    te_last = [x for x in data["w_te"] if x[1] >= 10]
    res = {"budget": {"epochs_per_phase": EPOCHS, "train_samples_phase1": len(first),
                      "train_samples_phase2": len(last), "seeds": SEEDS}}
    for name, cls, tseed in (("A", SchemeA, seed), ("B", SchemeB, seed + 100)):
        torch.manual_seed(tseed)
        m = cls(PosEncoder())
        train_word_subset(m, first, tseed)
        acc1 = acc_word(m, te_first)
        old_before = {k: v.clone() for k, v in m.old_params().items()}
        new_before = {k: v.clone() for k, v in m.new_params().items()}
        train_word_subset(m, last, tseed)
        acc2 = acc_word(m, te_last)
        acc3 = acc_word(m, te_first)
        old_after = m.old_params(); new_after = m.new_params()
        old_chg = {k: float((old_after[k] - old_before[k]).norm() / (old_before[k].norm() + 1e-8))
                   for k in old_before}
        new_chg = {k: float((new_after[k] - new_before[k]).norm() / (new_before[k].norm() + 1e-8))
                   for k in new_before}
        res[name] = {"first10_after_phase1": acc1, "last10_after_phase2": acc2,
                     "first10_retest": acc3, "old_weight_change": old_chg,
                     "new_weight_change": new_chg}
    return res


def agg(vals):
    return {"mean": float(sum(vals) / len(vals)), "min": float(min(vals)), "max": float(max(vals))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    data = build_data()

    enc_params = sum(p.numel() for p in PosEncoder().parameters())
    out = {
        "meta": {
            "task": "TSK-DEL-1145",
            "schemes": {"A": "三层拆开：输入层 / 记忆层(原型库+联想召回) / 决策层(读出头)",
                        "B": "存算一体：输入层 / 同一张网 W 的动力学 / 读出头(B10 投影)",
                        "BASE": "无记忆循环基线：输入层 / 单次前馈 / 读出头"},
            "budget": {
                "epochs": EPOCHS, "seeds": SEEDS, "lr": LR, "batch": BATCH,
                "d": D, "K": K, "lmax": LMAX, "steps_max": STEPS,
                "A_alpha": A_ALPHA, "A_memory_steps": A_STEPS,
                "vocab": len(TOKENS),
                "encoder_params": enc_params,
                "memory_or_compute_params": {"A": K * D + K * D, "B": D * D + K * D, "BASE": D * D + K * D},
                "total_trainable_params": {"A": enc_params + 2 * K * D, "B": enc_params + D * D + K * D,
                                           "BASE": enc_params + D * D + K * D},
                "train_samples": {"M1-M4_shared_run": len(data["c_tr"]) + len(data["p_tr"]),
                                  "M5_phase1": sum(1 for x in data["w_tr"] if x[1] < 10),
                                  "M5_phase2": sum(1 for x in data["w_tr"] if x[1] >= 10)},
            },
            "data_counts": {k: len(v) for k, v in data.items() if isinstance(v, list)},
            "notes": [
                "M3 词序不设训练目标，只对共享输入层表示做探测（同 N0『一考卷一答案』口径）。",
                "M1-M4 共用一次训练（跨句指代+原型补全）；M5 按时序教学协议单独跑（同一预算四格）。",
                "M2 的步数 = 概率 margin 首次 >= 0.5 的拍数（上限 8 拍）；甲记忆层召回步数上限 2（A_STEPS）。",
                "显式跨句接口（IF-4 最小实现）：上句句末输入层表示，下句句首相加/并入驱动，仅一句生命周期，不走黑板槽。",
            ],
        },
        "seeds": {},
    }

    for seed in SEEDS:
        out["seeds"][str(seed)] = run_seed(seed, data)
    out["forgetting"] = {str(seed): run_forgetting_seed(seed, data) for seed in SEEDS}

    summary = {}
    for arm in ("A", "B", "BASE"):
        summary[arm] = {}
        for key in ("M1_proto_mask1", "M1_proto_mask2", "M1_proto_noise",
                    "M4_coref_with", "M4_coref_without", "M4_delta", "dead_proto_rate"):
            summary[arm][key] = agg([out["seeds"][str(s)][arm][key] for s in SEEDS])
        for key in ("rep_dist", "rep_dist_bag", "probe_acc", "probe_acc_bag"):
            summary[arm]["M3_" + key] = agg([out["seeds"][str(s)][arm]["M3"][key] for s in SEEDS])
        summary[arm]["proto_overlap_mean_cos"] = agg(
            [out["seeds"][str(s)][arm]["proto_overlap"]["overlap_mean_cos"] for s in SEEDS])
        for key in ("M2_margin_coref", "M2_margin_proto"):
            summary[arm][key + "_raw_median"] = agg([out["seeds"][str(s)][arm][key]["median"] for s in SEEDS])
            summary[arm][key + "_prob_median"] = agg([out["seeds"][str(s)][arm][key]["prob_median"] for s in SEEDS])
        for key in ("M2_steps_coref", "M2_steps_proto"):
            summary[arm][key + "_mean"] = agg([out["seeds"][str(s)][arm][key]["mean_steps"] for s in SEEDS])
            summary[arm][key + "_stopped_frac"] = agg([out["seeds"][str(s)][arm][key]["stopped_frac"] for s in SEEDS])
    for arm in ("A", "B"):
        summary[arm + "_M5"] = {}
        for key in ("first10_after_phase1", "last10_after_phase2", "first10_retest"):
            summary[arm + "_M5"][key] = agg([out["forgetting"][str(s)][arm][key] for s in SEEDS])
        summary[arm + "_M5"]["old_weight_change"] = agg(
            [list(out["forgetting"][str(s)][arm]["old_weight_change"].values())[0] for s in SEEDS])
    out["summary"] = summary

    txt = json.dumps(out, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
        print("wrote", args.out)
    else:
        print(txt)


if __name__ == "__main__":
    main()
