"""完备架构 B6 快层 + B7 写候选 + B8 新奇门 + B9 黑板 + B10 读出。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §6.1/6.2/6.3/7.4。
一个全局拍的流程（严格按文档顺序）：
  1. B5/B6/B4 各走一步，产出 C1/C2/C3
  2. B8 新奇门：novelty < 0.15 本拍出局；每源每 4 拍保底放行 1 次
  3. B9 竞争写：按分降序取前 min(n,8)，优先填空槽，否则换掉分最低的活跃槽
  4. 槽衰减：×0.9；低于 0.05 释放
  5. 广播：快照发给 B5、B6（下一拍回灌）与 B10
B6 权重 Wf 用同拍局部三因子规则改（不进 Adam），第三因子来自 B10 累计 logits。

本模块只实现单条样本的前向 + B6 局部更新；不含 B14/B15 外层循环、不含慢核反传训练。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F

K_SLOTS = 32
D_SLOT = 256
K_ACTIVE = 8
DECAY = 0.9
RELEASE_BELOW = 0.05
NOVELTY_TAU = 0.15
MIN_PASS_EVERY_N = 4
GAMMA_ELIGIBILITY = 0.8
ETA_FAST = 0.02
CLIP_FAST = 1.0


class Blackboard:
    """B9：32 槽 × 256 维，同时亮 ≤ 8，竞争写 + 衰减释放。"""

    def __init__(self) -> None:
        self.slot_vec = torch.zeros(K_SLOTS, D_SLOT)
        self.slot_score = torch.zeros(K_SLOTS)
        self.slot_active = torch.zeros(K_SLOTS, dtype=torch.bool)
        self._since_pass = {"C1": 0, "C2": 0, "C3": 0}

    def _active_mean64(self) -> torch.Tensor | None:
        if not bool(self.slot_active.any()):
            return None
        return self.slot_vec[self.slot_active, :64].mean(dim=0)

    def _novelty(self, cand64: torch.Tensor) -> float:
        mean64 = self._active_mean64()
        if mean64 is None:
            return 1.0
        cos = F.cosine_similarity(cand64.unsqueeze(0), mean64.unsqueeze(0)).item()
        return 1.0 - cos

    def step(self, candidates: dict[str, tuple[float, torch.Tensor]]) -> dict:
        """candidates: {src: (score, vec64)}。返回本拍统计，供 WS-LIVE / NG-LIVE 用。"""
        passed: dict[str, tuple[float, torch.Tensor]] = {}
        blocked: list[str] = []
        for src, (score, vec64) in candidates.items():
            nov = self._novelty(vec64)
            self._since_pass[src] = self._since_pass.get(src, 0) + 1
            forced = self._since_pass[src] >= MIN_PASS_EVERY_N
            if nov < NOVELTY_TAU and not forced:
                blocked.append(src)
                continue
            passed[src] = (score, vec64)
            self._since_pass[src] = 0

        order = sorted(passed.items(), key=lambda kv: -kv[1][0])
        replacements = 0
        new_writes = 0
        touched_slots: list[int] = []
        for _src, (score, vec64) in order:
            padded = torch.zeros(D_SLOT)
            padded[:64] = vec64
            active_count = int(self.slot_active.sum())
            # k_active=8 是同时亮的硬上限（跨 32 个物理槽位复用），不是「有没有空物理槽」
            if active_count < K_ACTIVE:
                empty = (~self.slot_active).nonzero(as_tuple=False).view(-1)
                idx = int(empty[0])
                self.slot_vec[idx] = padded
                self.slot_score[idx] = score
                self.slot_active[idx] = True
                new_writes += 1
                touched_slots.append(idx)
            else:
                active_idx = self.slot_active.nonzero(as_tuple=False).view(-1)
                scores = self.slot_score[active_idx]
                min_j = int(scores.argmin())
                min_idx = int(active_idx[min_j])
                if score > float(self.slot_score[min_idx]):
                    self.slot_vec[min_idx] = padded
                    self.slot_score[min_idx] = score
                    replacements += 1
                    touched_slots.append(min_idx)

        self.slot_score = torch.where(self.slot_active, self.slot_score * DECAY, self.slot_score)
        release = self.slot_active & (self.slot_score < RELEASE_BELOW)
        self.slot_active = self.slot_active & ~release
        self.slot_score = torch.where(release, torch.zeros_like(self.slot_score), self.slot_score)

        return {
            "blocked": blocked,
            "passed": list(passed.keys()),
            "replacements": replacements,
            "new_writes": new_writes,
            "active_count": int(self.slot_active.sum()),
            "touched_slots": touched_slots,
        }

    def broadcast64(self) -> torch.Tensor:
        if not bool(self.slot_active.any()):
            return torch.zeros(64)
        idx = self.slot_active.nonzero(as_tuple=False).view(-1)
        scores = self.slot_score[idx]
        w = scores / (scores.sum() + 1e-8)
        return (self.slot_vec[idx, :64] * w.unsqueeze(-1)).sum(dim=0)


def _score(vec64: torch.Tensor) -> float:
    return float(vec64.norm() / 8.0)


def _build_candidates(
    acc1: torch.Tensor, acc_f: torch.Tensor, c3_cumsum: torch.Tensor
) -> dict[str, tuple[float, torch.Tensor]]:
    """构造本拍三路竞争候选（修法d，2026-09-24 总裁已批准修改措施，反事实证据
    见 chendong_n0_score_fairness_probe.py：真跑3种子80拍循环，现稿口径
    (C1/C2用累计脉冲计数、C3用当拍瞬时向量) vs 统一口径(三路都用累计量)选出
    的黑板竞争赢家，24-29%的拍次不一致——量级不小，值得修）。

    此前 C3 用 `c3_vec`（当拍瞬时向量，latency单脉冲编码下每拍只有1维非零，
    极度稀疏）打分和取值，跟 C1/C2 用累计脉冲计数（随拍数增长、多维非零）
    量纲和信息量都不对等，C3 在竞争里天然处于劣势。改成 C3 也用累计量
    `c3_cumsum`（修法a已经算好的、按发放时刻加权的累计和，本身携带输入
    信息）参与打分和取值，三路统一为"累计"口径。
    """
    return {
        "C1": (_score(acc1.squeeze(0) if acc1.dim() > 1 else acc1), acc1.squeeze(0) if acc1.dim() > 1 else acc1),
        "C2": (_score(acc_f.squeeze(0) if acc_f.dim() > 1 else acc_f), acc_f.squeeze(0) if acc_f.dim() > 1 else acc_f),
        "C3": (_score(c3_cumsum), c3_cumsum),
    }


def third_factor_signed(acc10: torch.Tensor, y: int) -> float:
    """B6 局部规则第三因子（修法b，2026-09-24 总裁已批准修改措施，公式来源与
    设计理由见设计文档§7.4正文"为什么这里是一个手写公式"一节，不在此重复）。

    从"只有非负惊讶量级" `1-softmax(acc10)[y]`（恒>=0，Wf 只能单向增大，
    LTP-only，无法抑制/去相关）改成有符号版本：`2*softmax(acc10)[y]-1`
    （恒 in [-1,1]）。信息源不变，仍是直接从当前分类器 logits 读出来的量，
    不引入新的可学习参数：网络已答对(softmax[y]>0.5)为正(LTP，跟旧行为一致)，
    答错得离谱(softmax[y]<0.5)为负(LTD，此前完全没有这个方向)。
    """
    p_y = float(torch.softmax(acc10, dim=-1)[0, y])
    return 2.0 * p_y - 1.0


class B10Readout(nn.Module):
    """B10：64→20 读出突触 + LIF2，跟随同一个 8 拍全局循环持续注入。"""

    def __init__(self, n_cls: int = 20, beta: float = 0.9) -> None:
        super().__init__()
        import snntorch as snn

        self.fc = nn.Linear(64, n_cls)
        self.lif = snn.Leaky(beta=beta)

    def init_state(self) -> torch.Tensor:
        return self.lif.init_leaky()

    def step(self, r64: torch.Tensor, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spk, mem = self.lif(self.fc(r64.unsqueeze(0)), mem)
        return spk, mem

    def freeze_fc_rows(self, rows: range) -> None:
        """冻旧类输出行：反传后清零这些行的梯度（同 s5_embed_readout.py 的
        EmbedLifReadout.freeze_fc2_rows 同一套 hook 机制，用在 B10 读出上）。
        G4"已批手段"之一：阶段二只学新类输出行，不改旧类输出行的权重。
        """
        mask = torch.ones(self.fc.out_features, dtype=torch.bool)
        mask[list(rows)] = False  # False = 该行冻结

        def _hook_w(grad: torch.Tensor) -> torch.Tensor:
            g = grad.clone()
            g[~mask] = 0.0
            return g

        def _hook_b(grad: torch.Tensor) -> torch.Tensor:
            g = grad.clone()
            g[~mask] = 0.0
            return g

        self.fc.weight.register_hook(_hook_w)
        self.fc.bias.register_hook(_hook_b)


class B6FastLayer(nn.Module):
    """B6：Wf[64,64] 同拍局部三因子规则，不进 Adam。

    wf_init_std：设计稿 §7.4 写死为 0.05，此处保留为可传参数只为对照实验
    （在同一次 manual_seed 内一次性按目标方差采样，不会像"构造后再覆盖"
    那样多消耗一次随机数流、扰动后续模块的初值）。不传时严格等于设计默认值，
    不算改批准常数。
    """

    def __init__(self, beta: float = 0.9, wf_init_std: float = 0.05) -> None:
        super().__init__()
        import snntorch as snn

        self.Wf = torch.zeros(64, 64)
        nn.init.normal_(self.Wf, std=wf_init_std)
        self.Wf.requires_grad_(False)
        self.lif_f = snn.Leaky(beta=beta)

    def init_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.lif_f.init_leaky(), torch.zeros(64, 64)

    def step(
        self, s1: torch.Tensor, blackboard_feedback: torch.Tensor, mem_f: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Wf 用 detach+clone 的只读快照参与本拍前向：仅 detach 仍与 Wf 共享底层
        # 存储，之后 local_update 就地改 Wf 会让 matmul backward 保存的那份「同一块
        # 内存」在 backward 执行时已经不是前向时的值，PyTorch 会报「modified by an
        # inplace operation」。clone() 复制一份独立内存，backward 时读到的还是前向
        # 那一刻的值，Wf 自己的局部规则更新不受影响。
        wf_in = s1 @ self.Wf.detach().clone().T + blackboard_feedback.unsqueeze(0)
        sf, mem_f = self.lif_f(wf_in, mem_f)
        return sf, mem_f

    def local_update(
        self, s1: torch.Tensor, mem_f: torch.Tensor, e: torch.Tensor, m_t: float
    ) -> torch.Tensor:
        """资格迹 e ← γe + σ(mem_f)⊗s1；同拍改权 Wf ← clip(Wf + η·m·e, ±1)。返回新的 e。

        s1/mem_f 可能带梯度（来自 B2a/B5 或更外层的反传图），资格迹与就地改权本身
        不进 Adam、不参与反传，这里用 .detach() 明确切断，避免 in-place 写入触发
        autograd 版本号冲突，也避免意外把梯度带进局部规则。

        下标约定必须跟前向一致（2026-09-24 Fable架构评审指出的真bug，已修）：
        前向 `wf_in = s1 @ Wf.T`，即 `wf_in[j] = Σ_i s1[i]·Wf[j,i]`——Wf 是
        `[post=j, pre=i]` 约定。资格迹须用 `outer(σ(mem_f), s1)`（post 在前、
        pre 在后）才能落在同一个 `Wf[j,i]` 位置；此前写成 `outer(s1, σ(mem_f))`
        是转置的，会把更新记到 `Wf[i,j]`（对应前向里 pre=j→post=i 这条完全
        不同的连接）。目前因权重全正漂移看不出症状，一旦引入有符号第三因子
        就会把学习写到错的突触上，见 `test_local_update_eligibility_trace_
        matches_forward_index_convention`。同构的 B15.Wg 用的
        `outer(sig, x_d)` 顺序是对的，本次只是让 B6 跟它对齐。
        """
        sig = torch.sigmoid(mem_f).detach().squeeze(0)  # [64], post
        s1_d = s1.detach().squeeze(0)  # [64], pre
        e = GAMMA_ELIGIBILITY * e + torch.outer(sig, s1_d)
        self.Wf.add_(ETA_FAST * m_t * e)
        self.Wf.clamp_(-CLIP_FAST, CLIP_FAST)
        return e


def run_one_sample_tick_loop(
    v64: torch.Tensor,
    b6: B6FastLayer,
    b10: B10Readout,
    blackboard: Blackboard,
    lif5,
    y: int | None,
    t_steps: int = 8,
    g: float = 1.0,
    teach: bool = True,
    spikes4_override: torch.Tensor | None = None,
    write_log: list[dict] | None = None,
) -> dict:
    """跑一条样本的 8 拍全局循环，返回 WS-LIVE / NG-LIVE 统计与 20 类累计 logits。

    v64: B3 输出的实值电流 [1,64]。teach=True 时按 y 计算 m(t) 并同拍改 Wf；
    teach=False（考试/观察拍）m=0，Wf 不动。
    spikes4_override：若给定，跳过 v64→latency_encode，直接用这份 [T,1,64] 脉冲序列
    （T-INFO 自检需要"同一条样本、逆序后的脉冲序列"，不能重新从 v64 编码）。
    """
    from s5_b4_latency import latency_encode

    spikes4 = spikes4_override if spikes4_override is not None else latency_encode(v64, t_steps, g)

    mem5 = lif5.init_leaky()
    mem_f, e = b6.init_state()
    mem10 = b10.init_state()

    acc1 = torch.zeros(1, 64)  # C1 累计脉冲计数
    acc_f = torch.zeros(1, 64)  # C2 累计脉冲计数
    acc10 = torch.zeros(1, 20)  # B10 累计 logits
    prev_broadcast = torch.zeros(64)

    blocked_count = 0
    total_candidates = 0
    replacements_total = 0
    active_counts: list[int] = []
    ever_active = torch.zeros(K_SLOTS, dtype=torch.bool)
    new_or_replaced: set[int] = set()  # 本次 8 拍内新写入/换牌过的槽位号（B14 的 NEW_k）
    # 本步 8 拍 C3 注入向量的"按发放时刻加权"累计（B14 的 c3_k 用）。
    #
    # 2026-09-24 修法a（总裁已批准）：此前是纯 |x4_t| 逐拍累加，在 latency
    # 单脉冲编码下每维恰好发一次、幅值恒为 g，累加后逐维恒等于 g——是个跟
    # 输入内容完全无关的常数向量（Fable架构评审+E1实测确认，标准差精确为0）。
    # 改成按发放时刻加权：早发（原始幅值大，见 s5_b4_latency.py 的
    # t_i=round((1-u_i)*(T-1))）权重高、晚发权重低，还原 latency 编码里真正
    # 携带信息的"发放时刻早晚"，使 c3_k 重新携带输入内容。
    c3_cumsum = torch.zeros(64)

    for t in range(t_steps):
        x4 = spikes4[t]  # [1,64]
        s1, mem5 = lif5(x4, mem5)
        sf, mem_f = b6.step(s1, prev_broadcast, mem_f)

        acc1 = acc1 + s1
        acc_f = acc_f + sf
        c3_vec = x4.squeeze(0).abs()
        time_weight = 1.0 - t / max(t_steps - 1, 1)  # t=0(早发/强)权重1，t=T-1(晚发/弱)权重0
        c3_cumsum = c3_cumsum + time_weight * c3_vec.detach()

        candidates = _build_candidates(acc1, acc_f, c3_cumsum)
        total_candidates += len(candidates)
        stats = blackboard.step(candidates)
        blocked_count += len(stats["blocked"])
        replacements_total += stats["replacements"]
        active_counts.append(stats["active_count"])
        ever_active |= blackboard.slot_active
        new_or_replaced.update(stats["touched_slots"])

        r64 = blackboard.broadcast64()
        spk10, mem10 = b10.step(r64, mem10)
        acc10 = acc10 + spk10

        if write_log is not None and stats["touched_slots"]:
            # 睡眠回灌用的写日志（§7.5）：记这一拍新写入/换牌的槽内容 + 当时广播
            # 产生的 logits。只存向量，不存原文、不存标签。
            for idx in stats["touched_slots"]:
                write_log.append(
                    {
                        "vec64": blackboard.slot_vec[idx, :64].clone().detach(),
                        "score": float(blackboard.slot_score[idx]),
                        "logits_at_broadcast": acc10.clone().detach(),
                    }
                )

        if teach and y is not None:
            m_t = third_factor_signed(acc10, y)
        else:
            m_t = 0.0
        e = b6.local_update(s1, mem_f, e, m_t)

        prev_broadcast = r64

    return {
        "acc10_logits": acc10,
        "gate_block_rate": blocked_count / max(total_candidates, 1),
        "replacements": replacements_total,
        "max_active": max(active_counts) if active_counts else 0,
        "slots_used": int(ever_active.sum()),
        "new_or_replaced_slots": sorted(new_or_replaced),
        "c3_cumsum_abs": c3_cumsum,
        "last_m_t": m_t,  # 本次 8 拍最后一拍的 m(t)，供 B15/Wg 局部规则"同一个m"复用
    }
