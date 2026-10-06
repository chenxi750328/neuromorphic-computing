"""B14 命题生成器 + B15 外层循环控制器（会上裁定补上的一块）。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md「运行原理」。

B14：从本外层步新写入/换牌的黑板槽（NEW_k）里挑分最高的一条，过 Wp+LIF_p 变成
候选命题 cand_k，再过 PROP-GATE（PG-1/PG-2，同新奇门 τ=0.15）才记作 p_k。
B15：混合门 Wg+LIF_g 算 q_{k+1}=（1−g）q_k+g·p_k，回注 B4；停机门 Wh+LIF_h 算
halt_k，H1（halt≥0.5）/H2（无命题）/H3（安全帽 K_loop=6）三态停机。

本文件已接训练：字突触、读出、Wp、Wh 共用一个 Adam。停机的教师信号来自命题自己：
相对上一步的变化若 1−余弦 ≤ 0.15，目标是 1，否则是 0；第一步没有上一步，目标是 0。
教学时每条样本另按最多 6 步跑一遍，只把这份二元交叉熵加进同一次更新。
这一路不改字突触、读出、命题突触和混合门。Wg 仍走快层那套局部规则。
run_outer_loop 支持可选 write_log，供阶段末读出对照和句后整理。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F

from s5_arch_blackboard import (
    GAMMA_ELIGIBILITY,
    ETA_FAST,
    CLIP_FAST,
    Blackboard,
    run_one_sample_tick_loop,
)

PROP_GATE_TAU = 0.15
K_LOOP = 6
HALT_THRESHOLD = 0.5


class B14Proposition(nn.Module):
    """命题突触 Wp[64,64]（初值单位阵）+ 命题层 LIF_p（64 神经元，8 拍）。"""

    def __init__(self, beta: float = 0.9, t_steps: int = 8) -> None:
        super().__init__()
        import snntorch as snn

        self.Wp = nn.Linear(64, 64, bias=False)
        with torch.no_grad():
            self.Wp.weight.copy_(torch.eye(64))
        self.lif_p = snn.Leaky(beta=beta)
        self.t_steps = t_steps

    def propose(self, slot_content_64: torch.Tensor, return_gate: bool = False):
        x = self.Wp(slot_content_64.unsqueeze(0))
        mem = self.lif_p.init_leaky()
        acc = torch.zeros(1, 64)
        sig_sum = torch.zeros(1, 64)  # O1：Σ_t σ(mem_p)，记分表 e_p 的 post 一路
        for _ in range(self.t_steps):
            spk, mem = self.lif_p(x, mem)
            acc = acc + spk
            sig_sum = sig_sum + torch.sigmoid(mem.detach())
        n = acc.norm()
        out = acc / n if float(n) > 0 else acc
        if return_gate:
            return out.squeeze(0), sig_sum.squeeze(0)
        return out.squeeze(0)


def prop_gate(
    cand_k: torch.Tensor, q_k: torch.Tensor, c3_k: torch.Tensor, tau: float = PROP_GATE_TAU
) -> tuple[bool, bool, float, float]:
    """PG-1（对 q_k）、PG-2（对 c3_k），返回 (pg1过, pg2过, novelty1, novelty2)。"""
    cos1 = float(F.cosine_similarity(cand_k.unsqueeze(0), q_k.unsqueeze(0)).item())
    cos2 = float(F.cosine_similarity(cand_k.unsqueeze(0), c3_k.unsqueeze(0)).item())
    nov1 = 1.0 - cos1
    nov2 = 1.0 - cos2
    # 用余弦和 1−τ 比。恰好余弦 = 0.85 时，1−余弦在浮点里略大于 0.15，
    # 若直接比新奇度会把这一条放行。正文要求恰好 0.15 不过。
    limit = 1.0 - tau
    return cos1 < limit, cos2 < limit, nov1, nov2


def _spike_count_at_bias(beta: float, bias: float, t_steps: int) -> int:
    import snntorch as snn

    probe = snn.Leaky(beta=beta)
    mem = probe.init_leaky()
    total = 0
    for _ in range(t_steps):
        spk, mem = probe(torch.tensor([[bias]]), mem)
        total += int(spk.item())
    return total


def _bias_lower_bound(beta: float, target_spikes: int, t_steps: int) -> float:
    """发放数 ≥ target_spikes 的下沿。台阶函数，返回实测达到的那一侧，不取未测过的中点。"""
    lo, hi = 0.0, 5.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if _spike_count_at_bias(beta, mid, t_steps) < target_spikes:
            lo = mid
        else:
            hi = mid
    return hi


def _calibrate_constant_bias(beta: float, target_spikes: int, t_steps: int = 8) -> float:
    """用恒定输入标定 bias：使 t_steps 拍恰好发 target_spikes 个脉冲。
    只用合成常数输入，不看考卷、不看验收三数（§6.6.3 原文纪律）。

    发放数随 bias 是台阶。取「恰好发这么多个」这一档的中点，不贴下沿。
    贴下沿时浮点一舍就会掉回下一档（停机门曾因此 8 拍只发 1 个，初始停机分 0.125；
    设计要的是 2 个、0.25）。
    """
    low = _bias_lower_bound(beta, target_spikes, t_steps)
    high = _bias_lower_bound(beta, target_spikes + 1, t_steps)
    mid = (low + high) / 2.0
    got = _spike_count_at_bias(beta, mid, t_steps)
    if got != target_spikes:
        raise RuntimeError(
            f"bias 标定没有落到恰好 {target_spikes} 个脉冲，实测 {got}（bias={mid}）"
        )
    return mid


class B15OuterLoop(nn.Module):
    """混合门 Wg[128,64]+LIF_g（初始≈0.5/0.5等权）+ 停机门 Wh[8,1]+bias+LIF_h。"""

    def __init__(self, beta: float = 0.9, t_steps: int = 8) -> None:
        super().__init__()
        import snntorch as snn

        self.Wg = nn.Linear(128, 64, bias=False)
        nn.init.zeros_(self.Wg.weight)
        self.lif_g = snn.Leaky(beta=beta)
        g_bias = _calibrate_constant_bias(beta, target_spikes=4, t_steps=t_steps)
        self.register_buffer("g_bias", torch.full((64,), g_bias))

        self.Wh = nn.Linear(8, 1, bias=True)
        nn.init.zeros_(self.Wh.weight)
        nn.init.zeros_(self.Wh.bias)
        self.lif_h = snn.Leaky(beta=beta)
        h_bias = _calibrate_constant_bias(beta, target_spikes=2, t_steps=t_steps)
        self.register_buffer("h_bias", torch.tensor([h_bias]))

        self.t_steps = t_steps
        # 资格迹要跟权重一起存。不登记的话，第二进程从 0 重积，和一次跑完不是同一条更新。
        self.register_buffer("e_g", torch.zeros(64, 128))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        key = prefix + "e_g"
        if key not in state_dict:
            # 旧检查点没有这份迹，按零接着训。新检查点会把它存下来。
            state_dict[key] = torch.zeros(64, 128)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def mix(
        self, q_k: torch.Tensor, p_k: torch.Tensor, m_t: float = 0.0, update: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """update=True 时同拍局部规则改 Wg（§6.6.3：与 B6 同一套规则、同一个 m；
        本实现按"与Wf同构"合理外推——文档没给出 Wg 资格迹的显式输入配对公式，
        用 [q_k;p_k]（Wg 的前突触输入）⊗ σ(LIF_g 膜电位) 作资格迹，是 Wf 那套
        规则（s1⊗σ(mem_f)）在 Wg 输入维度上的直接类推，不是凭空发明新机制。
        """
        x = torch.cat([q_k, p_k]).unsqueeze(0)  # [1,128]
        # 同 B6 的 Wf：局部规则会就地改 Wg.weight，若外层反传图（Wp/B2a/B10）
        # 保存了 Wg.weight 的引用，就地修改会触发 autograd 版本号冲突。用
        # detach().clone() 独立复制一份参与前向，不影响 Wg 自己的局部更新。
        wg_snapshot = self.Wg.weight.detach().clone()
        cur = F.linear(x, wg_snapshot) + self.g_bias.unsqueeze(0)
        mem = self.lif_g.init_leaky()
        acc = torch.zeros(1, 64)
        for _ in range(self.t_steps):
            spk, mem = self.lif_g(cur, mem)
            acc = acc + spk
        g_k = (acc / self.t_steps).squeeze(0)  # [64] ∈ [0,1] 逐维混合比例

        if update:
            sig = torch.sigmoid(mem).detach().squeeze(0)  # [64]
            x_d = x.detach().squeeze(0)  # [128]
            self.e_g = GAMMA_ELIGIBILITY * self.e_g + torch.outer(sig, x_d)  # [64,128]
            with torch.no_grad():
                self.Wg.weight.add_(ETA_FAST * m_t * self.e_g)
                self.Wg.weight.clamp_(-CLIP_FAST, CLIP_FAST)

        q_next = (1.0 - g_k) * q_k + g_k * p_k
        n = q_next.norm()
        q_next = q_next / n if float(n) > 0 else q_next
        return q_next, g_k

    def halt(self, h_k_features: torch.Tensor) -> float:
        cur = self.Wh(h_k_features.unsqueeze(0)) + self.h_bias.unsqueeze(0)
        mem = self.lif_h.init_leaky()
        acc = torch.zeros(1, 1)
        for _ in range(self.t_steps):
            spk, mem = self.lif_h(cur, mem)
            acc = acc + spk
        return float((acc / self.t_steps).item())

    def halt_gate(self, h_k_features: torch.Tensor) -> torch.Tensor:
        """O4：停机门前向，返回 Σ_t σ(mem_h)，供停机记分表 e_h = σ(mem_h)⊗h_k 用。"""
        cur = self.Wh(h_k_features.unsqueeze(0)) + self.h_bias.unsqueeze(0)
        mem = self.lif_h.init_leaky()
        sig_sum = torch.zeros(1, 1)
        for _ in range(self.t_steps):
            _spk, mem = self.lif_h(cur, mem)
            sig_sum = sig_sum + torch.sigmoid(mem.detach())
        return sig_sum.squeeze(0)  # [1]

    def halt_train_step(
        self, h_k_features: torch.Tensor, converged_target: float, opt: torch.optim.Optimizer
    ) -> tuple[float, float]:
        """Wh 自监督反传：教师信号是"命题相对上一步不再变"（converged_target，
        [0,1] 连续值，1=很像上一条命题=该停，调用方按 cos_sim(p_k,p_{k-1}) 算，
        不用标签、不用验收三数）。二元交叉熵，走一步。返回 (loss, 预测发放率)。
        """
        cur = self.Wh(h_k_features.unsqueeze(0)) + self.h_bias.unsqueeze(0)
        mem = self.lif_h.init_leaky()
        acc = torch.zeros(1, 1)
        for _ in range(self.t_steps):
            spk, mem = self.lif_h(cur, mem)
            acc = acc + spk
        rate = (acc / self.t_steps).clamp(1e-6, 1.0 - 1e-6)
        target = torch.tensor([[converged_target]], dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
        loss = F.binary_cross_entropy(rate, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return float(loss.detach()), float(rate.detach().item())

    def halt_bce(self, h_k_features: torch.Tensor, target: float) -> torch.Tensor:
        """停机二元交叉熵，不 step。教师是 0/1：命题相对上一步已不再变则为 1。"""
        cur = self.Wh(h_k_features.unsqueeze(0)) + self.h_bias.unsqueeze(0)
        mem = self.lif_h.init_leaky()
        acc = torch.zeros(1, 1)
        for _ in range(self.t_steps):
            spk, mem = self.lif_h(cur, mem)
            acc = acc + spk
        rate = (acc / self.t_steps).clamp(1e-6, 1.0 - 1e-6)
        tgt = torch.tensor([[target]], dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
        return F.binary_cross_entropy(rate, tgt)


def halt_target(feat1: float) -> float:
    """1 − cos ≤ τ 时这一步该停。k=1 的 feat1 固定为 1，目标是 0。"""
    return 1.0 if feat1 <= PROP_GATE_TAU else 0.0


def halt_target_from_cosine(cos: float, tau: float = PROP_GATE_TAU) -> float:
    """余弦不低于 1−τ 时该停。恰好 0.85 也该停。"""
    return 1.0 if cos >= (1.0 - tau) else 0.0


def select_live_new_slot(blackboard, new_k) -> int | None:
    """8 拍结束时，只在仍亮着的新槽里取当前分最高的一条。

    本步写过、但结束前已经掉到 0.05 以下的槽是空的，不拿来做命题。
    分数相同的时候保留原先的次序：先遇到的那条留下。
    """
    best_idx = None
    best_score = None
    for idx in new_k:
        if not bool(blackboard.slot_active[idx]):
            continue
        score = float(blackboard.slot_score[idx])
        if best_score is None or score > best_score:
            best_score = score
            best_idx = int(idx)
    return best_idx


def wh_cap_bce(v64_initial: torch.Tensor, b6, b10, b14: B14Proposition, b15: B15OuterLoop, lif5_factory):
    """教学期额外按安全帽跑满。只建 Wh 的损失，不改 Wf / Wg / Wp，不写黑板日志。

    H2 仍是硬停：没有命题就没有下一步。H1 在这一路上不截断。
    """
    blackboard = Blackboard()
    q_k = v64_initial.detach()
    q_k = q_k.squeeze(0) if q_k.dim() > 1 else q_k
    prev_argmax: int | None = None
    p_history: list[torch.Tensor] = []
    terms: list[torch.Tensor] = []

    for k in range(1, K_LOOP + 1):
        with torch.no_grad():
            stats = run_one_sample_tick_loop(
                q_k.unsqueeze(0), b6, b10, blackboard, lif5_factory(),
                y=None, t_steps=8, teach=False,
            )
            last_logits = stats["acc10_logits"]
            new_k = stats["new_or_replaced_slots"]
            s_star = select_live_new_slot(blackboard, new_k)
            if s_star is None:
                break
            cand_k = b14.propose(blackboard.slot_vec[s_star, :64].clone())
            c3_k = stats["c3_cumsum_abs"]
            c3_k = c3_k / (c3_k.norm() + 1e-8)
            pg1, pg2, nov1, nov2 = prop_gate(cand_k, q_k, c3_k)
            if not (pg1 and pg2):
                break
            p_k = cand_k.detach()
            p_history.append(p_k)
            if len(p_history) < 2:
                feat1 = 1.0
                target = halt_target(feat1)
            else:
                cos_prev = float(
                    F.cosine_similarity(p_k.unsqueeze(0), p_history[-2].unsqueeze(0)).item()
                )
                feat1 = 1.0 - cos_prev
                target = halt_target_from_cosine(cos_prev)
            feat4 = len(new_k) / 8.0
            top2 = torch.topk(last_logits, min(2, last_logits.shape[-1]), dim=-1).values.squeeze(0)
            feat6 = float((top2[0] - top2[-1]) / 8.0)
            argmax_now = int(last_logits.argmax(dim=-1).item())
            feat7 = 1.0 if (prev_argmax is not None and argmax_now == prev_argmax) else 0.0
            prev_argmax = argmax_now
            h_k = torch.tensor(
                [feat1, nov1, nov2, feat4, float(stats["gate_block_rate"]), feat6, feat7, k / K_LOOP],
                dtype=torch.float32,
            )
            q_next = q_k
            if k < K_LOOP:
                q_next, _g = b15.mix(q_k, p_k, m_t=0.0, update=False)
        terms.append(b15.halt_bce(h_k, target))
        if k == K_LOOP:
            break
        q_k = q_next

    if not terms:
        return None
    return torch.stack(terms).sum()


def run_outer_loop(
    v64_initial: torch.Tensor,
    b6,
    b10,
    b14: B14Proposition,
    b15: B15OuterLoop,
    lif5_factory,
    blackboard,
    y: int | None,
    teach: bool = True,
    k_loop: int = K_LOOP,
    train_wp_opt: torch.optim.Optimizer | None = None,
    train_wh_opt: torch.optim.Optimizer | None = None,
    update_wg: bool = False,
    write_log: list[dict] | None = None,
    ewc: dict | None = None,
    wh_cap_supervise: bool = False,
    online_ce: bool = False,
    answer_head=None,
    answer_text: str | None = None,
    answer_extra_detach: bool = False,
    answer_slot_extra: bool = False,
    answer_slot_k: int = 1,
    answer_use_front: bool = True,
    o3_layer=None,
    o3_input: str = "r64",
    o1_local=None,
    x_E: torch.Tensor | None = None,
    o2_stdp=None,
    o5_keep_k: int | None = None,
    o6_growth=None,
    ind_head=None,
    ind_opt: torch.optim.Optimizer | None = None,
    ind_input: str = "front",
    stdp_win=None,
    workspace=None,
    ws_read_alpha: float = 0.5,
    isolate_b10_input: bool = False,
    train_b10_opt: torch.optim.Optimizer | None = None,
) -> dict:
    """跑一条样本最多 k_loop 个外层步，返回停机原因/步数/逐步统计。

    黑板不清空：跨外层步继续用同一块（由调用方传入的 blackboard 实例负责）。
    write_log：透传给每个外层步内部的 run_one_sample_tick_loop，累计本条样本
    全部外层步的黑板写日志（阶段末读出对照和句后整理用）。调用方传同一个 list 进来，
    跨样本继续 append 即可攒出整个教学阶段的写日志。
    ewc：可选，{"fisher": {name: tensor}, "theta_star": {name: tensor},
    "lambda": float, "named_params": {name: Parameter}}。给慢核反传那条路
    （train_wp_opt 覆盖的参数）加 EWC 惩罚项，λ·Σ fisher·(θ-θ*)²，跟
    chendong_n0_train.py 的 _train_embed_ewc 同一套公式，用在完备架构的
    阶段二（G4"已批手段"：旧行冻结+EWC）。named_params 须与 train_wp_opt
    绑定的是同一批 Parameter 对象。
    """
    cap_bce = None
    if wh_cap_supervise and teach and train_wp_opt is not None:
        cap_bce = wh_cap_bce(v64_initial, b6, b10, b14, b15, lif5_factory)

    q_k = v64_initial.squeeze(0) if v64_initial.dim() > 1 else v64_initial
    prev_argmax: int | None = None
    p_history: list[torch.Tensor] = []
    halt_hist: list[float] = []
    tick_blocked = 0
    tick_candidates = 0
    replacements = 0
    max_active = 0
    slots_used = 0
    m_values: list[float] = []
    m_abs_sum = 0.0
    m_signed_sum = 0.0
    m_n = 0
    o5_active_sum = 0.0  # O5：慢核活动单元数累计（跨外层步）
    o6_acc1 = torch.zeros(1, 64)  # O6：本条样本慢核脉冲计数累计（生长信号用）
    stop_reason = "H3"
    k_stop = 0
    last_logits = None
    last_answer_loss = None
    last_answer_text = None
    last_answer_p = None
    last_tick_r64 = None
    per_step: list[dict] = []

    for k in range(1, k_loop + 1):
        # 黑板跨步留着槽里的数，但梯度不跟着走。否则停在后面几步时，损失会沿旧槽展开到第一步。
        blackboard.slot_vec = blackboard.slot_vec.detach()
        lif5 = lif5_factory()
        # 第16条 可编程工作区：外层每个新步开头读一次（read_mean），以固定系数 α 并进前提
        # q_k 后再进本步 8 拍。工作区全 0（还没写过）时 q_in 逐值 = q_k，行为与原来一致。
        q_in = q_k
        if workspace is not None:
            ws_vec = workspace.read_mean()
            if float(ws_vec.norm()) > 0.0:
                q_in = q_k + ws_read_alpha * ws_vec
                _n = q_in.norm()
                q_in = q_in / _n if float(_n) > 0 else q_in
        stats = run_one_sample_tick_loop(
            q_in.unsqueeze(0),
            b6,
            b10,
            blackboard,
            lif5,
            y=y,
            t_steps=8,
            teach=teach,
            write_log=write_log,
            online_ce=online_ce,
            online_opt=train_wp_opt,
            answer_head=answer_head,
            answer_text=answer_text,
            # 前端电流给答案头读。默认接上（不 detach）：写字损失会顺这条反传路塑前端编码，
            # 实测这是换问法 6/20→9/20 的来源。detach 掉则增益消失（掉到 4/20），只作对照开关。
            # answer_use_front=False 时不给前端（例如只读亮槽的 slot-only 配置）。
            answer_extra=(None if not answer_use_front else (
                v64_initial.detach() if answer_extra_detach else v64_initial)),
            answer_slot_extra=answer_slot_extra,
            answer_slot_k=answer_slot_k,
            o3_layer=o3_layer,
            o3_input=o3_input,
            o1_local=o1_local,
            x_E=x_E,
            o2_stdp=o2_stdp,
            o5_keep_k=o5_keep_k,
            ind_head=ind_head,
            ind_input=ind_input,
            stdp_win=stdp_win,
            workspace=workspace,
            isolate_b10_input=isolate_b10_input,
        )
        last_logits = stats["acc10_logits"]
        last_ind_logits = stats["acc_ind_logits"]
        last_b6 = stats["acc_f_spikes"]
        o6_acc1 = o6_acc1 + stats["acc1_spikes"].detach()
        last_answer_loss = stats["answer_loss"]
        last_answer_text = stats["answer_text"]
        last_answer_p = stats["answer_target_p"]
        last_tick_r64 = stats["tick_r64"]
        tick_blocked += int(stats["blocked_count"])
        tick_candidates += int(stats["total_candidates"])
        replacements += int(stats["replacements"])
        max_active = max(max_active, int(stats["max_active"]))
        slots_used = max(slots_used, int(stats["slots_used"]))
        if teach:
            m_values.append(float(stats["last_m_t"]))
            m_abs_sum += float(stats["m_abs_sum"])
            m_signed_sum += float(stats["m_signed_sum"])
            m_n += int(stats["m_n"])
        o5_active_sum += float(stats.get("o5_active_sum", 0.0))
        new_k = stats["new_or_replaced_slots"]
        s_star = select_live_new_slot(blackboard, new_k)

        if s_star is None:
            stop_reason, k_stop = "H2", k
            per_step.append({"k": k, "stop": "H2_no_live_new_slot"})
            break

        slot_content = blackboard.slot_vec[s_star, :64].detach().clone()

        cand_k = b14.propose(slot_content)
        if o1_local is not None and o1_local.e_prop is not None:
            _cand_k, _sig_p = b14.propose(slot_content, return_gate=True)
            o1_local.touch_prop(slot_content, _sig_p)
            o1_local.apply_prop(float(stats["last_m_t"]))
            cand_k = _cand_k
        c3_k = stats["c3_cumsum_abs"]
        c3_k = c3_k / (c3_k.norm() + 1e-8)
        pg1, pg2, nov1, nov2 = prop_gate(cand_k, q_in, c3_k)

        if not (pg1 and pg2):
            stop_reason, k_stop = "H2", k
            per_step.append({
                "k": k,
                "stop": "H2_prop_gate_fail",
                "pg1": bool(pg1),
                "pg2": bool(pg2),
                "nov1": nov1,
                "nov2": nov2,
            })
            break

        p_k = cand_k
        p_history.append(p_k)

        feat1 = (
            1.0
            if len(p_history) < 2
            else 1.0 - float(F.cosine_similarity(p_k.unsqueeze(0), p_history[-2].unsqueeze(0)).item())
        )
        feat2, feat3 = nov1, nov2
        feat4 = len(new_k) / 8.0
        feat5 = stats["gate_block_rate"]
        top2 = torch.topk(last_logits, min(2, last_logits.shape[-1]), dim=-1).values.squeeze(0)
        feat6 = float((top2[0] - top2[-1]) / 8.0)
        argmax_now = int(last_logits.argmax(dim=-1).item())
        feat7 = 1.0 if (prev_argmax is not None and argmax_now == prev_argmax) else 0.0
        prev_argmax = argmax_now
        feat8 = k / K_LOOP

        h_k = torch.tensor([feat1, feat2, feat3, feat4, feat5, feat6, feat7, feat8], dtype=torch.float32)

        step_record: dict = {"k": k}

        # 旧的停机自监督。正式教学改走额外 6 步，这条只在 wh_cap 关掉时留下。
        # 考试 teach=False，Adam 不走，这条也不跑。
        if teach and train_wh_opt is not None and not wh_cap_supervise and len(p_history) >= 2:
            cos_prev = float(
                F.cosine_similarity(p_k.unsqueeze(0), p_history[-2].unsqueeze(0)).item()
            )
            converged_target = max(0.0, cos_prev)  # 越像上一条命题=越该停
            wh_loss, _wh_rate = b15.halt_train_step(h_k.detach(), converged_target, train_wh_opt)
            step_record["wh_train_loss"] = wh_loss

        # O4：停机突触也走记分表，不做反向。目标来自命题相对上一步是否不再变（0/1）。
        if teach and o1_local is not None and o1_local.e_halt is not None:
            if len(p_history) >= 2:
                cos_prev_o4 = float(
                    F.cosine_similarity(p_k.unsqueeze(0), p_history[-2].unsqueeze(0)).item()
                )
                halt_target = halt_target_from_cosine(cos_prev_o4)
            else:
                halt_target = 0.0
            sig_h = b15.halt_gate(h_k)
            o1_local.touch_halt(h_k, sig_h)
            o1_local.apply_halt(halt_target)

        halt_k = b15.halt(h_k)
        halt_hist.append(halt_k)
        step_record.update({"halt_k": halt_k, "h_k": h_k.tolist()})
        per_step.append(step_record)

        # 命题门过了就混合。停机分过线、走到上限，都是混合之后才停：
        # 新前提不再往下送，混合门这一步的局部规则仍要算。
        # 回注只留一步：旧前提切断后再混。命题用的槽内容也切断，下一步的损失
        # 能走到这一步的命题突触，走不到再往前的前提。
        q_k, _g_k = b15.mix(
            q_in.detach(),
            p_k,
            # 设计稿没给 Wg 资格迹的逐拍配对公式（§L51/§6.6.3）。用「本步最后一次
            # 真正带调制那拍的 m」，与 Wf 同一个第三因子；补位拍的 0 不参与，否则
            # 答案长度 < 8 时 Wg 恒拿 0、LOOP-LIVE(d) 结构性不过。旧字段 last_m_t
            # 仍照原样保留给 O1 探针/m_values，不改它们的行为。
            m_t=stats.get("m_step_t", stats["last_m_t"]),
            update=update_wg,
        )

        if halt_k >= HALT_THRESHOLD:
            stop_reason, k_stop = "H1", k
            break

        if k == k_loop:
            stop_reason, k_stop = "H3", k
            break

    loss = None
    answer_step = train_wp_opt is not None and teach and answer_head is not None and last_answer_loss is not None
    class_step = train_wp_opt is not None and teach and answer_head is None and y is not None and last_logits is not None
    if answer_step:
        loss = None if online_ce else last_answer_loss
    elif class_step:
        loss = None if online_ce else F.cross_entropy(last_logits, torch.tensor([y]))
    if answer_step or class_step:
        if ewc is not None:
            fisher = ewc["fisher"]
            theta_star = ewc["theta_star"]
            lam = ewc["lambda"]
            named = ewc["named_params"]
            ewc_pen = torch.zeros(())
            for n, f in fisher.items():
                p = named[n]
                ewc_pen = ewc_pen + (f * (p - theta_star[n]) ** 2).sum()
            ewc_term = lam * ewc_pen
            loss = ewc_term if loss is None else loss + ewc_term
        if cap_bce is not None:
            loss = cap_bce if loss is None else loss + cap_bce
        if loss is not None:
            train_wp_opt.zero_grad(set_to_none=True)
            if train_b10_opt is not None:
                train_b10_opt.zero_grad(set_to_none=True)
            loss.backward()
            train_wp_opt.step()
            if train_b10_opt is not None:
                train_b10_opt.step()

    # O6：一条教句跑完外层后，用这句慢核脉冲计数决定要不要长新连接。默认 None=不长。
    o6_grown = 0
    if teach and o6_growth is not None:
        o6_grown = int(o6_growth.maybe_grow(o6_acc1.squeeze(0)))

    # 独立读出（第 12 条）：教句时用独立头自己的 Adam 做一次交叉熵，不动 B10、不叠 EWC。
    ind_loss = None
    if teach and ind_head is not None and ind_opt is not None and y is not None and answer_head is None:
        ind_loss = F.cross_entropy(last_ind_logits, torch.tensor([y]))
        ind_opt.zero_grad(set_to_none=True)
        ind_loss.backward()
        ind_opt.step()

    return {
        "k_stop": k_stop,
        "stop_reason": stop_reason,
        "halt_history": halt_hist,
        "final_logits": last_logits,
        "n_propositions": len(p_history),
        "per_step": per_step,
        "tick_blocked": tick_blocked,
        "tick_candidates": tick_candidates,
        "replacements": replacements,
        "max_active": max_active,
        "slots_used": slots_used,
        "m_values": m_values,
        "m_abs_sum": m_abs_sum,
        "m_signed_sum": m_signed_sum,
        "m_n": m_n,
        "answer_text": last_answer_text,
        "answer_loss": last_answer_loss,
        "answer_target_p": last_answer_p,
        "tick_r64": last_tick_r64,
        "o5_active_sum": o5_active_sum,
        "o6_grown": o6_grown,
        "ind_logits": last_ind_logits,
        "b6_repr": last_b6,
        "ws_writes": workspace.n_writes if workspace is not None else 0,
        "ws_reads": workspace.n_reads if workspace is not None else 0,
    }
