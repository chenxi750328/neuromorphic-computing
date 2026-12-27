#!/usr/bin/env python3
"""N0 真实 20 条事实 · 两方案并行实现（TSK-DEL-1147，执行总裁裁决 TSK-DEC-1041 选项 C）

本文件是「实验取证件」，不是 chendong/ 产线实现：
- 不改 chendong/scripts/*、不改 B1–B15、不改 20 条基线事实（exam-facts-v0.jsonl 只读）。
- 两臂 + 无记忆循环基线共用同一输入层（位置编码，IF-1 最小实现）与同一读出头参数量（800）。

方案甲（三层拆开）：输入层(位置编码) -> 记忆层(原型库 P + 吸引子联想召回, 2 步上限) -> 决策层(读出头 R)
方案乙（存算一体）：输入层(同一位置编码) -> 同一张网 W 的动力学(8 拍上限, 记与算同一批突触) -> 读出头 R
基线（无记忆循环）：输入层 -> 单次前馈 W1 -> 读出头 R；无记忆循环、无动力学

口径（对齐 TSK-DEL-1144 §2 M1–M6 / TSK-DEL-1145 最小实验）：
- 模型对 20 条事实做 20 类判定（label 0..19），答案字符串由 label 映射（一一对应，等价「答对答案」）。
- 同考卷（20 条真实事实）、同种子集 [0,1,2]、同预算四格（epoch / 参数 / 训练样本数 / 种子集）。
- 只报读数、不预设胜者；不合成总分。

只用本目录文件 + 固定随机种子即可复现；CPU-only（不需要 GPU）。
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

D = 20            # 隐维（同最小实验：N0 64 维 / 20 类，等比缩小）
K = 20            # 类数 = 事实数
EPOCHS = 8        # 每个训练阶段遍数（同 N0 现行 8 epoch 口径）
SEEDS = [0, 1, 2]
STEPS = 8         # 乙：动力学步数上限（对应 N0 的 8 拍）
A_ALPHA = 0.2     # 甲：记忆层泄漏积分系数
A_STEPS = 2       # 甲：记忆层联想召回步数上限
LR = 0.02
BATCH = 128
MASK = "<MASK>"
PAD = "<PAD>"

DEFAULT_FACTS = Path(__file__).resolve().parents[3] / "chendong/data/exam-facts-v0.jsonl"

# 20 条基线事实（chendong/data/exam-facts-v0.jsonl）的期望 sha256 —— **硬编码字面量**（TSK-DEL-1149）。
# 硬条件（陈正齐 ac-confirm §一(a) A1）：不得从结果 JSON / README / 任何可变文件读取；
# 否则又变成「拿自己的产物证明自己」的自证循环。改基线任一字节 ⇒ load_facts 拒跑（rc=2）。
EXPECTED_FACTS_SHA256 = "8b66130582344f0027f0056b7d31c781a033e3819dae9e1f5ef6154b3f04e688"
EXPECTED_FACTS_ROWS = 20


# ---------------- 真实 20 条事实（只读） ----------------
def facts_sha256(path: str | Path = DEFAULT_FACTS) -> str:
    """磁盘上 20 条基线事实文件的 sha256（十六进制）。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_facts(path: str | Path = DEFAULT_FACTS) -> list[dict]:
    """唯一入口：先校验基线 sha256（硬编码常量），不匹配即拒跑（rc=2，stderr 报实际/期望两哈希）。

    TSK-DEL-1149（TSK-DEL-1147 第二席核验 F1）：此前只有行数/标签断言，不校验内容未变 ——
    基线被改了 1 个字节能照样跑完。现在期望哈希写死在代码里（见 EXPECTED_FACTS_SHA256）。
    """
    actual = facts_sha256(path)
    if actual != EXPECTED_FACTS_SHA256:
        print(
            "基线 sha256 不匹配: 实际 %s / 期望 %s（%s）—— 20 条基线事实只读，拒跑（TSK-DEL-1149）"
            % (actual, EXPECTED_FACTS_SHA256, path),
            file=sys.stderr,
        )
        raise SystemExit(2)
    facts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                facts.append(json.loads(line))
    assert len(facts) == EXPECTED_FACTS_ROWS, f"20 条基线事实应为 20 条，实得 {len(facts)}"
    assert [f["label"] for f in facts] == list(range(20))
    return facts


def build_vocab(facts: list[dict]) -> list[str]:
    chars: set[str] = set()
    for f in facts:
        chars |= set(f["teach"]) | set(f["exam"]) | set(f["answer"])
    return sorted(chars) + [MASK, PAD]


def _tok(s: str) -> list[str]:
    return list(s)


def _pos(n: int, step: int, rem: int) -> list[int]:
    return [i for i in range(n) if i % step == rem]


def build_data(facts: list[dict]) -> dict:
    """考卷构造（全部由真实 20 条事实派生，不改原文件）。

    - 教句/换问法：teach / exam 原文。
    - M1 遮挡（遮挡比例对齐最小实验：约 1/4 与 1/2）：训练遮位置 i%4==1 与 i%4==2；
      测试遮位置 i%4==0（留出位置，约 25%）、i%2==0（约 50%）、位置 i%4==0 换错字（加噪）、
      换问法 i%4==1 遮挡（考卷残缺线索，约 25%）。
    - M3 词序：真句 vs 交换相邻异字，每句取 4 个交换位（同字多重集）；最后 1 个交换位作探测留出。
    - M4 跨句：上一句 = 同事实教句（显式 IF-4 加性上下文通道），对照：不带上一句 / 带错上一句（下一事实教句）。
    - M5 时序：先教 label 0–9，再教 label 10–19。
    """
    vocab = build_vocab(facts)
    t2i = {t: i for i, t in enumerate(vocab)}
    teach = [_tok(f["teach"]) for f in facts]
    exam = [_tok(f["exam"]) for f in facts]
    labels = [f["label"] for f in facts]
    lmax = max(max(len(s) for s in teach), max(len(s) for s in exam))

    rows_teach = list(zip(teach, labels))
    rows_exam = list(zip(exam, labels))

    def masked(toks, positions):
        out = list(toks)
        for p in positions:
            if p < len(out):
                out[p] = MASK
        return out

    tr_mask, te_mask25, te_mask50, te_noise, te_exam_mask25 = [], [], [], [], []
    for i, (toks, _) in enumerate(zip(teach, labels)):
        tr_mask.append((masked(toks, _pos(len(toks), 4, 1)), labels[i]))
        tr_mask.append((masked(toks, _pos(len(toks), 4, 2)), labels[i]))
        te_mask25.append((masked(toks, _pos(len(toks), 4, 0)), labels[i]))
        te_mask50.append((masked(toks, _pos(len(toks), 2, 0)), labels[i]))
        rng = random.Random(9000 + i)
        wrong_pool = [c for c in vocab if c not in (MASK, PAD) and c not in toks]
        q = list(toks)
        for p in _pos(len(toks), 4, 0):
            q[p] = rng.choice(wrong_pool)
        te_noise.append((q, labels[i]))
        ex = exam[i]
        te_exam_mask25.append((masked(ex, _pos(len(ex), 4, 1)), labels[i]))

    # M3 词序最小对：交换相邻异字（每句最多 4 个交换位，最后 1 个作探测留出）
    wo_pairs = []
    for i, toks in enumerate(teach):
        idxs = [j for j in range(len(toks) - 1) if toks[j] != toks[j + 1]]
        assert len(idxs) >= 2, f"教句 {i} 相邻异字位置不足 2 个"
        if len(idxs) > 4:
            idxs = [idxs[int(k * (len(idxs) - 1) / 3)] for k in range(4)]
            idxs = sorted(set(idxs))
        swaps = []
        for j in idxs:
            sw = list(toks)
            sw[j], sw[j + 1] = sw[j + 1], sw[j]
            swaps.append(sw)
        wo_pairs.append({"orig": toks, "swaps": swaps, "label": i, "swap_positions": idxs})

    return {
        "vocab": vocab, "t2i": t2i, "lmax": lmax,
        "teach": teach, "exam": exam, "labels": labels,
        "rows_teach": rows_teach, "rows_exam": rows_exam,
        "train_shared": rows_teach + tr_mask,
        "te_mask25": te_mask25, "te_mask50": te_mask50, "te_noise": te_noise,
        "te_exam_mask25": te_exam_mask25,
        "wrong_ctx_rows": rows_teach[1:] + rows_teach[:1],
        "wo_pairs": wo_pairs,
        "m5_first": [r for r in rows_teach if r[1] < 10],
        "m5_last": [r for r in rows_teach if r[1] >= 10],
        "exam_first10": [r for r in rows_exam if r[1] < 10],
        "exam_last10": [r for r in rows_exam if r[1] >= 10],
    }


# ---------------- 共享输入层（IF-1 最小实现：按位置编码，保留词序） ----------------
class PosEncoder(nn.Module):
    def __init__(self, vocab: int, d: int = D, lmax: int = 1, use_pos: bool = True):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.lmax = lmax
        self.use_pos = use_pos
        self.W = nn.Parameter(torch.randn(lmax, d, d) * 0.05) if use_pos else None

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, L = ids.shape
        if L < self.lmax:
            pad = torch.full((B, self.lmax - L), ids.new_tensor(0), dtype=torch.long)
            # pad 用 <PAD> 的 id 在调用方保证（ids 已在 to_ids 里 pad 过）；这里只处理兜底
            ids = torch.cat([ids, pad], dim=1)
        x = self.emb(ids)
        if not self.use_pos:
            return x.sum(dim=1)
        h = torch.zeros(B, self.emb.embedding_dim)
        for i in range(self.lmax):
            h = h + x[:, i] @ self.W[i].T
        return h


def to_ids(rows, t2i, lmax, pad_id):
    """rows: list[(tokens, ...)] -> LongTensor [N, lmax]（右侧补 <PAD>）"""
    out = []
    for tokens in rows:
        ids = [t2i[t] for t in tokens]
        ids = ids + [pad_id] * (lmax - len(ids))
        out.append(ids)
    return torch.tensor(out, dtype=torch.long)


# ---------------- 方案甲：三层拆开 ----------------
class SchemeA(nn.Module):
    """输入层 -> 记忆层(原型库 P + 吸引子联想召回) -> 决策层(读出头 R 竞争/早停)."""

    def __init__(self, enc: PosEncoder):
        super().__init__()
        self.enc = enc
        self.P = nn.Parameter(torch.randn(K, D) * 0.1)  # 记忆层：原型库
        self.R = nn.Parameter(torch.randn(K, D) * 0.1)  # 决策层：读出头

    def memory(self, h: torch.Tensor, steps: int = A_STEPS) -> torch.Tensor:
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
        return self.enc(ids)  # 显式跨句接口（IF-4 最小实现）

    def old_params(self):
        return {"P_old_rows": self.P[:10].detach().clone()}

    def new_params(self):
        return {"P_new_rows": self.P[10:].detach().clone()}


# ---------------- 方案乙：存算一体 ----------------
class SchemeB(nn.Module):
    """输入层 -> 同一张网 W 的动力学（记与算同一批突触）-> 读出头 R."""

    def __init__(self, enc: PosEncoder):
        super().__init__()
        self.enc = enc
        self.W = nn.Parameter(torch.randn(D, D) * 0.1)
        self.R = nn.Parameter(torch.randn(K, D) * 0.1)

    def forward(self, ids, ctx=None):
        h = self.enc(ids)
        drive = h if ctx is None else h + ctx
        x = drive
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


# ---------------- 基线：无记忆循环（单次前馈） ----------------
class SchemeBase(nn.Module):
    def __init__(self, enc: PosEncoder):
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


# ---------------- 训练 ----------------
def train_rows(model, rows, t2i, lmax, pad_id, seed, epochs=EPOCHS, lr=LR, batch=BATCH):
    """同一批行、同一顺序、同一 Adam/学习率/批大小（三组同预算）。"""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    n = len(rows)
    for _ in range(epochs):
        order = torch.randperm(n, generator=g).tolist()
        for s in range(0, n, batch):
            b = [rows[i] for i in order[s:s + batch]]
            ids = to_ids([x[0] for x in b], t2i, lmax, pad_id)
            y = torch.tensor([x[1] for x in b], dtype=torch.long)
            opt.zero_grad()
            F.cross_entropy(model(ids)[0], y).backward()
            opt.step()


# ---------------- 度量 ----------------
def _logits(model, rows, t2i, lmax, pad_id, with_ctx=False, ctx_rows=None):
    ids = to_ids([x[0] for x in rows], t2i, lmax, pad_id)
    if with_ctx:
        cids = to_ids([x[0] for x in ctx_rows], t2i, lmax, pad_id)
        logits, _ = model(ids, ctx=model.context(cids))
    else:
        logits, _ = model(ids)
    return logits


def acc(model, rows, data, with_ctx=False, ctx_rows=None):
    with torch.no_grad():
        logits = _logits(model, rows, data["t2i"], data["lmax"], data["t2i"][PAD],
                         with_ctx=with_ctx, ctx_rows=ctx_rows)
    y = torch.tensor([x[1] for x in rows], dtype=torch.long)
    return float((logits.argmax(-1) == y).float().mean())


def margin_stats(model, rows, data, with_ctx=False, ctx_rows=None):
    with torch.no_grad():
        logits = _logits(model, rows, data["t2i"], data["lmax"], data["t2i"][PAD],
                         with_ctx=with_ctx, ctx_rows=ctx_rows)
    top2 = logits.topk(2, dim=-1).values
    raw = (top2[:, 0] - top2[:, 1]).tolist()
    p = F.softmax(logits, dim=-1).topk(2, dim=-1).values
    pm = (p[:, 0] - p[:, 1]).tolist()
    raw.sort()
    pm.sort()
    q = lambda arr, x: arr[int(x * (len(arr) - 1))]
    return {"median": q(raw, 0.5), "q25": q(raw, 0.25), "q75": q(raw, 0.75),
            "prob_median": q(pm, 0.5), "prob_q25": q(pm, 0.25), "prob_q75": q(pm, 0.75)}


def _hid(model, rows, data, with_ctx=False, ctx_rows=None):
    ids = to_ids([x[0] for x in rows], data["t2i"], data["lmax"], data["t2i"][PAD])
    if with_ctx:
        cids = to_ids([x[0] for x in ctx_rows], data["t2i"], data["lmax"], data["t2i"][PAD])
        return model.enc(ids) + model.context(cids)
    return model.enc(ids)


def stop_steps(model, rows, data, threshold=0.5, with_ctx=False, ctx_rows=None):
    """早停步数：概率 margin 首次 >= threshold 的步（逐样本）。

    甲：记忆层最多 A_STEPS 步；乙：动力学最多 STEPS 步；基线：单次前馈（1 步，无早停）。
    """
    with torch.no_grad():
        h = _hid(model, rows, data, with_ctx=with_ctx, ctx_rows=ctx_rows)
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


def word_order_metrics(model, data):
    """M3：真句 vs 交换相邻异字（同字多重集）的表示距离（含词袋对照）. 表示取输入层 enc。"""
    orig = [p["orig"] for p in data["wo_pairs"]]
    swaps = [sw for p in data["wo_pairs"] for sw in p["swaps"]]
    with torch.no_grad():
        ids = to_ids(orig, data["t2i"], data["lmax"], data["t2i"][PAD])
        ids_s = to_ids(swaps, data["t2i"], data["lmax"], data["t2i"][PAD])
        h = model.enc(ids).repeat_interleave(torch.tensor([len(p["swaps"]) for p in data["wo_pairs"]]), dim=0)
        h_s = model.enc(ids_s)
        dvec = 1 - F.cosine_similarity(h, h_s, dim=-1)
        dist = float(dvec.mean())
        dist_min = float(dvec.min())
        bag = PosEncoder(len(data["vocab"]), d=D, lmax=data["lmax"], use_pos=False)
        bag.emb.load_state_dict(model.enc.emb.state_dict())
        hb = bag(ids).repeat_interleave(torch.tensor([len(p["swaps"]) for p in data["wo_pairs"]]), dim=0)
        hb_s = bag(ids_s)
        dvec_bag = 1 - F.cosine_similarity(hb, hb_s, dim=-1)
        dist_bag = float(dvec_bag.mean())
        dist_min_bag = float(dvec_bag.min())
    return {"rep_dist": dist, "rep_dist_bag": dist_bag,
            "rep_dist_min": dist_min, "rep_dist_min_bag": dist_min_bag}


def linear_probe_acc(feats, y, feats_te, y_te, epochs=200):
    lin = nn.Linear(feats.shape[1], 2)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(lin(feats), y).backward()
        opt.step()
    with torch.no_grad():
        return float((lin(feats_te).argmax(-1) == y_te).float().mean())


def probe_scores(model, data):
    """M3：冻结表示上的线性探测（原序/异序 二分类）vs 词袋（一热，无位置）.

    每句最多 4 个交换位：前 k-1 个作训练、最后一个作测试（留出）；所有 20 句的原句也作训练。
    词袋特征对原句/异序句逐值相同 ⇒ 词袋探测只能 0.5。
    """
    pairs = data["wo_pairs"]

    def rows(side):  # side: "train" / "test"
        tokens, y = [], []
        for p in pairs:
            n_sw = len(p["swaps"]) - 1  # 最后 1 个留出
            if side == "train":
                tokens.append(p["orig"]); y.append(0)
                for sw in p["swaps"][:n_sw]:
                    tokens.append(sw); y.append(1)
            else:
                tokens.append(p["orig"]); y.append(0)
                tokens.append(p["swaps"][-1]); y.append(1)
        return tokens, torch.tensor(y, dtype=torch.long)

    t_tr, y_tr = rows("train")
    t_te, y_te = rows("test")
    with torch.no_grad():
        x_tr = model.enc(to_ids(t_tr, data["t2i"], data["lmax"], data["t2i"][PAD]))
        x_te = model.enc(to_ids(t_te, data["t2i"], data["lmax"], data["t2i"][PAD]))
    probe = linear_probe_acc(x_tr, y_tr, x_te, y_te)

    V = len(data["vocab"])

    def bag_feats(tokens):
        out = torch.zeros(len(tokens), V)
        for i, toks in enumerate(tokens):
            for t in toks:
                out[i, data["t2i"][t]] = 1.0
        return out

    bag = linear_probe_acc(bag_feats(t_tr), y_tr, bag_feats(t_te), y_te)
    return {"probe_acc": probe, "probe_acc_bag": bag}


def overlap_stats(model, data):
    """集合重叠度：20 个事实完整教句表示两两平均余弦（甲用 P 行；乙/基线用各自末态）."""
    ids = to_ids(data["teach"], data["t2i"], data["lmax"], data["t2i"][PAD])
    with torch.no_grad():
        if isinstance(model, SchemeA):
            reps = model.P
        else:
            reps = model.state(ids)
        rn = F.normalize(reps, dim=-1)
        sim = rn @ rn.T
        n = sim.shape[0]
    return {"overlap_mean_cos": float((sim.sum() - sim.diag().sum()) / (n * (n - 1)))}


def dead_class_rate(model, rows, data):
    with torch.no_grad():
        preds = _logits(model, rows, data["t2i"], data["lmax"], data["t2i"][PAD]).argmax(-1).tolist()
    return 1.0 - len(set(preds)) / K


# ---------------- 单种子：M1–M4（共用一次训练） ----------------
def run_seed(seed, data):
    t2i = data["t2i"]
    lmax = data["lmax"]
    pad_id = t2i[PAD]
    vocab_n = len(data["vocab"])
    arms = {}
    for name, cls in (("A", SchemeA), ("B", SchemeB), ("BASE", SchemeBase)):
        torch.manual_seed(seed)
        enc = PosEncoder(vocab_n, d=D, lmax=lmax)
        m = cls(enc)
        train_rows(m, data["train_shared"], t2i, lmax, pad_id, seed)
        arms[name] = m
    out = {}
    for name, m in arms.items():
        r = {
            "teach_acc": acc(m, data["rows_teach"], data),
            "exam_acc": acc(m, data["rows_exam"], data),
            "M1_mask25": acc(m, data["te_mask25"], data),
            "M1_mask50": acc(m, data["te_mask50"], data),
            "M1_noise": acc(m, data["te_noise"], data),
            "M1_exam_mask25": acc(m, data["te_exam_mask25"], data),
            "M2_margin_exam": margin_stats(m, data["rows_exam"], data),
            "M2_margin_mask25": margin_stats(m, data["te_mask25"], data),
            "M2_steps_exam": stop_steps(m, data["rows_exam"], data),
            "M2_steps_mask25": stop_steps(m, data["te_mask25"], data),
            "M4_exam_with_ctx": acc(m, data["rows_exam"], data, with_ctx=True, ctx_rows=data["rows_teach"]),
            "M4_exam_without_ctx": acc(m, data["rows_exam"], data),
            "M4_exam_with_wrong_ctx": acc(m, data["rows_exam"], data, with_ctx=True, ctx_rows=data["wrong_ctx_rows"]),
            "proto_overlap": overlap_stats(m, data),
            "dead_class_rate": dead_class_rate(m, data["te_mask25"], data),
        }
        r["M4_delta"] = r["M4_exam_with_ctx"] - r["M4_exam_without_ctx"]
        r["M3"] = word_order_metrics(m, data)
        r["M3"].update(probe_scores(m, data))
        out[name] = r
    return out


# ---------------- M5：先教前 10 再教后 10（时序协议，单独一次） ----------------
def run_forgetting_seed(seed, data):
    t2i = data["t2i"]
    lmax = data["lmax"]
    pad_id = t2i[PAD]
    vocab_n = len(data["vocab"])
    res = {}
    for name, cls in (("A", SchemeA), ("B", SchemeB), ("BASE", SchemeBase)):
        torch.manual_seed(seed)
        enc = PosEncoder(vocab_n, d=D, lmax=lmax)
        m = cls(enc)
        train_rows(m, data["m5_first"], t2i, lmax, pad_id, seed)
        first10_after_phase1 = acc(m, data["exam_first10"], data)
        old_before = {k: v.clone() for k, v in m.old_params().items()}
        new_before = {k: v.clone() for k, v in m.new_params().items()}
        train_rows(m, data["m5_last"], t2i, lmax, pad_id, seed)
        last10_after_phase2 = acc(m, data["exam_last10"], data)
        first10_retest = acc(m, data["exam_first10"], data)
        old_after = m.old_params()
        new_after = m.new_params()
        old_chg = {k: float((old_after[k] - old_before[k]).norm() / (old_before[k].norm() + 1e-8))
                   for k in old_before}
        new_chg = {k: float((new_after[k] - new_before[k]).norm() / (new_before[k].norm() + 1e-8))
                   for k in new_before}
        res[name] = {"first10_after_phase1": first10_after_phase1,
                     "last10_after_phase2": last10_after_phase2,
                     "first10_retest": first10_retest,
                     "old_weight_change": old_chg,
                     "new_weight_change": new_chg}
    return res


def agg(vals):
    return {"mean": float(sum(vals) / len(vals)), "min": float(min(vals)), "max": float(max(vals))}
