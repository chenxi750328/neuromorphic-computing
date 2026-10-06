"""完备架构 B6 快层 + B7 写候选 + B8 新奇门 + B9 黑板 + B10 读出。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md「运行原理」。
一个全局拍的流程（严格按文档顺序）：
  1. B4 的注入进慢核，快层吃慢核这一拍的脉冲和上一拍广播，感觉直达累加本拍注入
  2. B8 新奇门：novelty < 0.15 本拍出局；每源每 4 拍保底放行 1 次
  3. B9 竞争写：按分从高到低写。有空槽先填，满了只有更高分才换
  4. 槽衰减：×0.9；低于 0.05 释放
  5. 广播：下一拍回灌快层，这一拍进读出。不进慢核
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

    def _novelty(self, cand64: torch.Tensor) -> float:
        """和最近的一条亮槽比。和其中一条太像就挡。黑板还空，新奇度记 1。"""
        if not bool(self.slot_active.any()):
            return 1.0
        slots = self.slot_vec[self.slot_active, :64]
        cand = cand64.detach().reshape(1, -1).expand(slots.shape[0], -1)
        cos = F.cosine_similarity(cand, slots, dim=-1)
        return 1.0 - float(cos.max())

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

    def top_slot64(self, k: int = 1) -> torch.Tensor:
        """当拍分最高的前 k 个亮槽，按分数加权平均后的 64 维内容。
        k=1 是「最干净的那一条」（硬读）；k>1 是软读，弱化单一亮槽支配、单张抽错不至带偏。"""
        if not bool(self.slot_active.any()):
            return torch.zeros(64)
        idx = self.slot_active.nonzero(as_tuple=False).view(-1)
        scores = self.slot_score[idx]
        kk = max(1, min(int(k), int(idx.numel())))
        top = torch.topk(scores, kk).indices
        w = scores[top]
        w = w / (w.sum() + 1e-8)
        return (self.slot_vec[idx[top], :64] * w.unsqueeze(-1)).sum(dim=0)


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
    """B6 局部规则第三因子。公式在设计正文「运行原理」：m = 2·softmax(累计分数)[正确类] − 1。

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
        self.unfreeze_fc_rows()
        frozen = [int(i) for i in rows]
        mask = torch.ones(self.fc.out_features, dtype=torch.bool)
        mask[frozen] = False  # False = 该行冻结

        def _hook_w(grad: torch.Tensor) -> torch.Tensor:
            g = grad.clone()
            g[~mask] = 0.0
            return g

        def _hook_b(grad: torch.Tensor) -> torch.Tensor:
            g = grad.clone()
            g[~mask] = 0.0
            return g

        self._frozen_rows = frozen
        self._freeze_handles = [
            self.fc.weight.register_hook(_hook_w),
            self.fc.bias.register_hook(_hook_b),
        ]

    def unfreeze_fc_rows(self) -> None:
        """摘掉冻结钩子。读出对照和整理改整份读出，不受阶段二教学冻结约束。"""
        for handle in getattr(self, "_freeze_handles", []):
            handle.remove()
        self._freeze_handles = []
        self._frozen_rows = []

    def zero_frozen_adam_moments(self, opt: torch.optim.Optimizer, n_rows: int = 10) -> None:
        """冻行钉死：清掉 Adam 对前 n_rows 行的动量。只清梯度，旧动量仍会改权。"""
        for param in (self.fc.weight, self.fc.bias):
            state = opt.state.get(param)
            if not state:
                continue
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state:
                    state[key][:n_rows] = 0


class B6FastLayer(nn.Module):
    """B6：Wf[64,64] 同拍局部三因子规则，不进 Adam。

    wf_init_std：设计正文写死为 0.05，此处保留为可传参数只为对照实验
    （在同一次 manual_seed 内一次性按目标方差采样，不会像"构造后再覆盖"
    那样多消耗一次随机数流、扰动后续模块的初值）。不传时严格等于设计默认值，
    不算改批准常数。
    """

    def __init__(self, beta: float = 0.9, wf_init_std: float = 0.05) -> None:
        super().__init__()
        import snntorch as snn

        # 登记成 buffer：跨进程 load_state_dict 才能带回阶段一已经学过的 Wf。
        # 普通属性不进 state_dict，第二进程会把快层突触重置成初值。
        self.register_buffer("Wf", torch.zeros(64, 64))
        nn.init.normal_(self.Wf, std=wf_init_std)
        # 资格迹跟 Wf 一起进检查点。外层下一步接着累加，不在每个外层步开头清零。
        self.register_buffer("e", torch.zeros(64, 64))
        # O6 生长矩阵：默认全 0，前向 `Wf + G`。零初值时逐值等同只有 Wf（不改默认行为）。
        # 只有 O6 控制器在「太像就挡」放过一句时，才往这里写新连接（见 s5_o6_growth.py）。
        self.register_buffer("G", torch.zeros(64, 64))
        self.lif_f = snn.Leaky(beta=beta)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        wf_key = prefix + "Wf"
        if wf_key not in state_dict:
            # 更早的检查点没把快层突触存进文件。保留这次构造时的初值，不另抽一次。
            state_dict[wf_key] = self.Wf.detach().clone()
        key = prefix + "e"
        if key not in state_dict:
            # 旧检查点没有这份迹，按零接着训。新检查点会把它存下来。
            state_dict[key] = torch.zeros(64, 64)
        g_key = prefix + "G"
        if g_key not in state_dict:
            # 旧检查点没有生长矩阵，按零接着用（不生长）。
            state_dict[g_key] = torch.zeros(64, 64)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def init_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.lif_f.init_leaky(), self.e

    def step(
        self, s1: torch.Tensor, blackboard_feedback: torch.Tensor, mem_f: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Wf 用 detach+clone 的只读快照参与本拍前向：仅 detach 仍与 Wf 共享底层
        # 存储，之后 local_update 就地改 Wf 会让 matmul backward 保存的那份「同一块
        # 内存」在 backward 执行时已经不是前向时的值，PyTorch 会报「modified by an
        # inplace operation」。clone() 复制一份独立内存，backward 时读到的还是前向
        # 那一刻的值，Wf 自己的局部规则更新不受影响。
        wf_in = s1 @ (self.Wf.detach().clone() + self.G.detach().clone()).T + blackboard_feedback.unsqueeze(0)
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
        self.e.copy_(e.detach())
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
    online_ce: bool = False,
    online_opt: torch.optim.Optimizer | None = None,
    answer_head=None,
    answer_text: str | None = None,
    answer_extra: torch.Tensor | None = None,
    answer_slot_extra: bool = False,
    answer_slot_k: int = 1,
    o3_layer=None,
    o3_input: str = "r64",
    o1_local=None,
    x_E: torch.Tensor | None = None,
    o2_stdp=None,
    o5_keep_k: int | None = None,
    ind_head=None,
    ind_input: str = "front",
    stdp_win=None,
    workspace=None,
    ws_write_ticks: tuple[int, ...] = (0, 3),
    isolate_b10_input: bool = False,
) -> dict:
    """跑一条样本的 8 拍全局循环，返回 WS-LIVE / NG-LIVE 统计与 20 类累计 logits。

    v64: B3 输出的实值电流 [1,64]。teach=True 时按 y 计算 m(t) 并同拍改 Wf，
    资格迹写进 b6.e，下一个外层步接着累加。teach=False（考试/观察拍）不改 Wf，
    也不改已经存下的资格迹。
    spikes4_override：若给定，跳过 v64→latency_encode，直接用这份 [T,1,64] 脉冲序列
    （T-INFO 自检需要"同一条样本、逆序后的脉冲序列"，不能重新从 v64 编码）。
    """
    from s5_b4_latency import latency_encode

    # O8：这一步的 64 维电流是输入，不把上一拍已经反传过的图带进下一拍。
    # 每一拍仍调用读出，图从当前权重重新长出来。截断长度 1。
    v_for_encode = v64.detach() if online_ce and spikes4_override is None else v64
    spikes4 = spikes4_override if spikes4_override is not None else latency_encode(v_for_encode, t_steps, g)

    mem5 = lif5.init_leaky()
    mem_f, e = b6.init_state()
    mem10 = b10.init_state()
    mem_ans = answer_head.init_state() if answer_head is not None else None
    # 独立读出：另给一个 64→20 头，接 B3 前端电流 v64（不走黑板广播），每拍都读，累计 8 拍。
    # 默认 ind_head=None，行为与原来完全一致。
    ind_input = v64.reshape(-1)
    mem_ind = ind_head.init_state() if ind_head is not None else None
    answer_targets = None
    if answer_head is not None and answer_text is not None:
        from s5_answer import encode_answer

        answer_targets = encode_answer(answer_text, answer_head.symbols, t_steps)
    # 只监督到第一个停字。后面重复的停字若也进损失，停字占多数，网会每一拍都写停。
    answer_supervise = 0
    if answer_targets is not None:
        answer_supervise = answer_targets.index(len(answer_head.symbols) - 1) + 1

    acc1 = torch.zeros(1, 64)  # C1 累计脉冲计数
    acc_f = torch.zeros(1, 64)  # C2 累计脉冲计数
    acc10 = torch.zeros(1, 20)  # B10 累计 logits。临时读出，不是答案。
    acc_ind = torch.zeros(1, 20)  # 独立读出累计脉冲计数。默认不建（ind_head=None）。
    mem_ind = ind_head.init_state() if ind_head is not None else None
    answer_ids: list[int] = []
    tick_r64: list[torch.Tensor] = []
    answer_losses: list[torch.Tensor] = []
    answer_p_sum = 0.0
    use_answer = False
    answer_prev = None  # 上一拍写出的字（独热）。第一拍前是全零。
    prev_broadcast = torch.zeros(64)

    blocked_count = 0
    total_candidates = 0
    m_abs_sum = 0.0
    m_signed_sum = 0.0
    m_n = 0
    # 本步 8 拍里「最近一次真正带调制的那拍」的 m（不是补位拍的 0）。
    # B15/Wg 的局部规则每个外层步只更新一次、需要一个标量 m；设计稿 §L51/§6.6.3
    # 明确写「Wg 资格迹与门控 8 拍怎么逐拍配对，正文没有单独的公式」，故这里取
    # 与 Wf 同一个第三因子 m、在最后一次真正教学的那拍上的值。若沿用「最后一拍」
    # 的 m，任何答案长度 < 8 的样本最后一拍都会被补位置 0 → Wg 恒不更新。
    m_step_t = 0.0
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
    if o2_stdp is not None:
        o2_stdp.reset_traces()  # O2：迹按句清零
    if stdp_win is not None:
        stdp_win.reset()  # 第14条：窗内脉冲对按句清零
    o5_active_sum = 0.0  # O5：慢核每拍活动单元数的累计（用于算活动比例）

    for t in range(t_steps):
        x4 = spikes4[t]  # [1,64]
        s1, mem5 = lif5(x4, mem5)
        # O5：少放行。每一拍在慢核脉冲上做 k-WTA——只保留膜电位最高的 k 个单元发放，
        # 其余本拍置 0。这是「少放行」，不是改权规则；阈值 k 是本条新加的，不动 B8 的 τ。
        # 默认 None=不抑制，行为与原来逐值一致。
        if o5_keep_k is not None and int(o5_keep_k) < s1.shape[-1]:
            k = int(o5_keep_k)
            top = torch.topk(mem5.reshape(-1), k).indices
            mask = torch.zeros_like(s1)
            mask[0, top] = 1.0
            s1 = s1 * mask
        o5_active_sum += float((s1 > 0).sum().item())
        sf, mem_f = b6.step(s1, prev_broadcast, mem_f)
        # O2：快层脉冲一出，就用它与慢核脉冲的先后改 Wf（两因子，不看 m）。
        if teach and o2_stdp is not None:
            o2_stdp.step(s1, sf)
        # 第14条：按拍记下 s1/sf 的发放，样本跑完再按显式时间窗结算。
        if teach and stdp_win is not None:
            stdp_win.record(s1, sf)

        if online_ce:
            acc1 = acc1.detach() + s1
            acc_f = acc_f.detach() + sf
        else:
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
        tick_r64.append(r64.detach().clone())
        # 第16条 可编程工作区：在指定两拍（默认 t=0、t=3）把当拍黑板广播写进工作区，
        # 地址 = t mod N。默认 workspace=None=不建、逐值等同原来。
        if workspace is not None and t in ws_write_ticks:
            workspace.write(t % workspace.n_reg, r64)
        # B10 输入隔离（推进面对照，默认 False=行为不变）：True 时把喂给 B10 的 r64 先
        # detach，切断 B10 读出损失沿 r64 回灌 B6/前端的反传路径——B10 自己仍照常更新
        # （其 fc 的梯度来自损失对 fc 的直接依赖），只断掉它对上游的那一支。
        b10_in = r64.detach() if isolate_b10_input else r64
        spk10, mem10 = b10.step(b10_in, mem10)
        # O3：与读出并联的全 0 快层。默认 o3_layer=None，行为与原来完全一致。
        # o3_input 指定这块乘哪一个 64 维：r64=读出自己在读的广播向量（默认），s1=慢核本拍脉冲。
        if o3_layer is not None:
            o3_in = s1 if o3_input == "s1" else r64
            spk10 = spk10 + o3_layer(o3_in)
        # 独立读出（第 12 条）：另给一个读出头，不接黑板广播 r64，直接接 B3 前端电流 v64_initial。
        # 每一拍都读（沿用 B10 的节奏），累计到 acc_ind。默认 ind_head=None=不建。
        # ind_head 用与 B10Readout 相同的结构（64→20 + LIF），故共用 mem 形状。
        if ind_head is not None:
            # 独立头接 B3 前端电流（默认）或黑板广播 r64（ind_input="r64"）。用 detach 切断：
            # 它只学自己的 fc，不把梯度灌回前端，也不与 B10 那条反传图共享
            # （否则同一份 v64 图会被 backward 两次）。
            ind_in = r64 if ind_input == "r64" else v64.detach()
            spk_ind, mem_ind = ind_head.step(ind_in.detach().reshape(-1), mem_ind)
            acc_ind = acc_ind + spk_ind
        logits_ans = None
        if answer_head is not None:
            extra_t = answer_extra
            if answer_slot_extra:
                slot = blackboard.top_slot64(answer_slot_k).reshape(1, -1)
                extra_t = slot if extra_t is None else torch.cat([extra_t, slot], dim=-1)
            logits_ans = answer_head.scores(r64, t, answer_prev, extra_t)
            _spk_ans, mem_ans = answer_head.lif(logits_ans, mem_ans)
            sym_t = int(logits_ans.argmax(dim=-1).item())
            answer_ids.append(sym_t)
            # 教的时候用卷上的字喂回（teacher forcing）；考试用自己刚写的字。
            nxt = answer_targets[t] if answer_targets is not None else sym_t
            answer_prev = F.one_hot(
                torch.tensor([nxt], device=logits_ans.device), len(answer_head.symbols)
            ).float()
        use_answer = answer_head is not None and answer_targets is not None
        supervise_t = use_answer and t < answer_supervise
        if online_ce and teach and online_opt is not None and (supervise_t or (y is not None and not use_answer)):
            if use_answer:
                from s5_answer import answer_tick_loss

                loss_t = answer_tick_loss(
                    logits_ans, answer_targets[t], len(answer_head.symbols) - 1,
                    weight=getattr(answer_head, "class_weight", None),
                )
            else:
                acc10 = acc10.detach() + spk10
                loss_t = F.cross_entropy(acc10, torch.tensor([int(y)], device=acc10.device))
            online_opt.zero_grad(set_to_none=True)
            loss_t.backward()
            online_opt.step()
            mem10 = mem10.detach()
            mem5 = mem5.detach()
            mem_f = mem_f.detach()
            if mem_ans is not None:
                mem_ans = mem_ans.detach()
            blackboard.slot_vec = blackboard.slot_vec.detach()
            r64 = r64.detach()
            if use_answer:
                acc10 = acc10.detach() + spk10.detach()
        else:
            acc10 = acc10 + spk10
            if supervise_t:
                from s5_answer import answer_tick_loss

                answer_losses.append(
                    answer_tick_loss(
                        logits_ans, answer_targets[t], len(answer_head.symbols) - 1,
                        weight=getattr(answer_head, "class_weight", None),
                    )
                )
                answer_p_sum += float(torch.softmax(logits_ans.detach(), dim=-1)[0, answer_targets[t]])

        live_slots = [
            idx for idx in stats["touched_slots"] if bool(blackboard.slot_active[idx])
        ]
        if write_log is not None and live_slots:
            # 读出对照和整理只记这一拍结束时仍亮着的槽。同一拍已经空掉的槽不进日志。
            # 只存向量、当时的分、这条槽自己的读出。不存原文，不存标签。
            from s5_arch_consolidate import _b10_logits_for_r64

            # 重跑读出会改掉 B10 神经元自己的膜电位。活路径下一拍靠传进去的 mem 接着算，
            # 但本拍结束时膜电位必须还是活路径留下的那份。
            saved_mem = b10.lif.mem.detach().clone()
            for idx in live_slots:
                vec64 = blackboard.slot_vec[idx, :64].clone().detach()
                with torch.no_grad():
                    slot_logits = _b10_logits_for_r64(b10, vec64)
                write_log.append(
                    {
                        "vec64": vec64,
                        "score": float(blackboard.slot_score[idx]),
                        "logits_at_broadcast": slot_logits.detach().clone(),
                    }
                )
            b10.lif.mem = saved_mem

        if teach and supervise_t:
            m_t = third_factor_signed(logits_ans.detach(), answer_targets[t])
            m_step_t = m_t
            m_abs_sum += abs(float(m_t))
            m_signed_sum += float(m_t)
            m_n += 1
            if o2_stdp is None and stdp_win is None:
                e = b6.local_update(s1, mem_f, e, m_t)
        elif teach and y is not None and answer_head is None:
            m_t = third_factor_signed(acc10, y)
            m_step_t = m_t
            m_abs_sum += abs(float(m_t))
            m_signed_sum += float(m_t)
            m_n += 1
            if o2_stdp is None and stdp_win is None:
                e = b6.local_update(s1, mem_f, e, m_t)
        else:
            # 考试不改 Wf，也不改已经存下的资格迹。
            m_t = 0.0

        # O1：三张表（字突触/读出）走记分表，仅教学、仅开启的块。命题突触在外层循环里改。
        if teach and o1_local is not None:
            if o1_local.e_syn is not None and x_E is not None:
                o1_local.touch_syn(x_E, torch.sigmoid(mem5.detach()))
                o1_local.apply_syn(m_t)
            if o1_local.e_readout is not None:
                o1_local.touch_readout(r64, torch.sigmoid(mem10.detach()))
                o1_local.apply_readout(m_t)

        prev_broadcast = r64

    # 第14条：8 拍跑完，按显式时间窗结算 Wf（只在教学拍）。
    if teach and stdp_win is not None:
        stdp_win.apply()

    answer_text_out = None
    if answer_head is not None:
        from s5_answer import decode_answer

        answer_text_out = decode_answer(answer_ids, answer_head.symbols)
    return {
        "acc10_logits": acc10,
        "acc_ind_logits": acc_ind,
        "acc1_spikes": acc1,
        "acc_f_spikes": acc_f,
        "gate_block_rate": blocked_count / max(total_candidates, 1),
        "blocked_count": blocked_count,
        "total_candidates": total_candidates,
        "replacements": replacements_total,
        "max_active": max(active_counts) if active_counts else 0,
        "slots_used": int(ever_active.sum()),
        "new_or_replaced_slots": sorted(new_or_replaced),
        "c3_cumsum_abs": c3_cumsum,
        "last_m_t": m_t,  # 本次 8 拍最后一拍的 m(t)，供 B15/Wg 局部规则"同一个m"复用
        "m_step_t": m_step_t,  # 本步最后一次「真正带调制」那拍的 m（补位拍的 0 不算），Wg 局部规则用它
        "m_abs_sum": m_abs_sum,
        "m_signed_sum": m_signed_sum,
        "m_n": m_n,
        "o5_active_sum": o5_active_sum,
        "answer_ids": answer_ids,
        "answer_text": answer_text_out,
        "answer_loss": torch.stack(answer_losses).sum() if answer_losses else None,
        "answer_target_p": (answer_p_sum / len(answer_losses)) if answer_losses else None,
        "tick_r64": tick_r64,
        "ws_writes": workspace.n_writes if workspace is not None else 0,
    }
