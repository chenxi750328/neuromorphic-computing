"""B14 命题生成器 + B15 外层循环控制器（会上裁定补上的一块）。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §6.6.1–6.6.3。

B14：从本外层步新写入/换牌的黑板槽（NEW_k）里挑分最高的一条，过 Wp+LIF_p 变成
候选命题 cand_k，再过 PROP-GATE（PG-1/PG-2，同新奇门 τ=0.15）才记作 p_k。
B15：混合门 Wg+LIF_g 算 q_{k+1}=（1−g）q_k+g·p_k，回注 B4；停机门 Wh+LIF_h 算
halt_k，H1（halt≥0.5）/H2（无命题）/H3（安全帽 K_loop=6）三态停机。

本文件已接训练：Wp 走慢核反传（同 B2a/B10 一个 Adam 组）、Wh 走自监督反传
（教师=命题收敛度）、Wg 走快层同拍局部规则（同构外推自 B6 的 Wf）。
LOOP-LIVE 四条判据 (a)(b)(c)(d) 均已过（见 test_s5_arch_outer_loop.py）。
run_outer_loop 支持可选 write_log 透传，供调用方攒阶段级写日志做睡眠回灌
（§7.5，见 chendong_n0_full_arch_train.py 的接线）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F

from s5_arch_blackboard import GAMMA_ELIGIBILITY, ETA_FAST, CLIP_FAST, run_one_sample_tick_loop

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

    def propose(self, slot_content_64: torch.Tensor) -> torch.Tensor:
        x = self.Wp(slot_content_64.unsqueeze(0))
        mem = self.lif_p.init_leaky()
        acc = torch.zeros(1, 64)
        for _ in range(self.t_steps):
            spk, mem = self.lif_p(x, mem)
            acc = acc + spk
        n = acc.norm()
        out = acc / n if float(n) > 0 else acc
        return out.squeeze(0)


def prop_gate(
    cand_k: torch.Tensor, q_k: torch.Tensor, c3_k: torch.Tensor, tau: float = PROP_GATE_TAU
) -> tuple[bool, bool, float, float]:
    """PG-1（对 q_k）、PG-2（对 c3_k），返回 (pg1过, pg2过, novelty1, novelty2)。"""
    cos1 = float(F.cosine_similarity(cand_k.unsqueeze(0), q_k.unsqueeze(0)).item())
    cos2 = float(F.cosine_similarity(cand_k.unsqueeze(0), c3_k.unsqueeze(0)).item())
    nov1 = 1.0 - cos1
    nov2 = 1.0 - cos2
    return nov1 > tau, nov2 > tau, nov1, nov2


def _calibrate_constant_bias(beta: float, target_spikes: int, t_steps: int = 8) -> float:
    """用恒定输入 + 二分搜索标定 bias：使 t_steps 拍恰好发 target_spikes 个脉冲。
    只用合成常数输入，不看考卷、不看验收三数（§6.6.3 原文纪律）。
    """
    import snntorch as snn

    lo, hi = 0.0, 5.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        probe = snn.Leaky(beta=beta)
        mem = probe.init_leaky()
        total = 0.0
        for _ in range(t_steps):
            spk, mem = probe(torch.tensor([[mid]]), mem)
            total += float(spk.item())
        if total < target_spikes:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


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
        self.e_g = torch.zeros(64, 128)  # Wg 的资格迹，形状同 Wg.weight [out=64,in=128]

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
) -> dict:
    """跑一条样本最多 k_loop 个外层步，返回停机原因/步数/逐步统计。

    黑板不清空：跨外层步继续用同一块（由调用方传入的 blackboard 实例负责）。
    write_log：透传给每个外层步内部的 run_one_sample_tick_loop，累计本条样本
    全部外层步的黑板写日志（§7.5 阶段末睡眠回灌用）。调用方传同一个 list 进来，
    跨样本继续 append 即可攒出整个教学阶段的写日志。
    ewc：可选，{"fisher": {name: tensor}, "theta_star": {name: tensor},
    "lambda": float, "named_params": {name: Parameter}}。给慢核反传那条路
    （train_wp_opt 覆盖的参数）加 EWC 惩罚项，λ·Σ fisher·(θ-θ*)²，跟
    chendong_n0_train.py 的 _train_embed_ewc 同一套公式，用在完备架构的
    阶段二（G4"已批手段"：旧行冻结+EWC）。named_params 须与 train_wp_opt
    绑定的是同一批 Parameter 对象。
    """
    q_k = v64_initial.squeeze(0) if v64_initial.dim() > 1 else v64_initial
    prev_argmax: int | None = None
    p_history: list[torch.Tensor] = []
    halt_hist: list[float] = []
    stop_reason = "H3"
    k_stop = 0
    last_logits = None
    per_step: list[dict] = []

    for k in range(1, k_loop + 1):
        lif5 = lif5_factory()
        stats = run_one_sample_tick_loop(
            q_k.unsqueeze(0),
            b6,
            b10,
            blackboard,
            lif5,
            y=y,
            t_steps=8,
            teach=teach,
            write_log=write_log,
        )
        last_logits = stats["acc10_logits"]
        new_k = stats["new_or_replaced_slots"]

        if not new_k:
            stop_reason, k_stop = "H2", k
            per_step.append({"k": k, "stop": "H2_no_new_k"})
            break

        scores = [(idx, float(blackboard.slot_score[idx])) for idx in new_k]
        s_star = max(scores, key=lambda t: t[1])[0]
        slot_content = blackboard.slot_vec[s_star, :64].clone()

        cand_k = b14.propose(slot_content)
        c3_k = stats["c3_cumsum_abs"]
        c3_k = c3_k / (c3_k.norm() + 1e-8)
        pg1, pg2, nov1, nov2 = prop_gate(cand_k, q_k, c3_k)

        if not (pg1 and pg2):
            stop_reason, k_stop = "H2", k
            per_step.append({"k": k, "stop": "H2_prop_gate_fail", "nov1": nov1, "nov2": nov2})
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
        feat8 = k / k_loop

        h_k = torch.tensor([feat1, feat2, feat3, feat4, feat5, feat6, feat7, feat8], dtype=torch.float32)

        step_record: dict = {"k": k}

        # Wh 自监督训练："命题相对上一步不再变"当教师信号，不用标签、不用验收三数
        if train_wh_opt is not None and len(p_history) >= 2:
            cos_prev = float(
                F.cosine_similarity(p_k.unsqueeze(0), p_history[-2].unsqueeze(0)).item()
            )
            converged_target = max(0.0, cos_prev)  # 越像上一条命题=越该停
            wh_loss, _wh_rate = b15.halt_train_step(h_k.detach(), converged_target, train_wh_opt)
            step_record["wh_train_loss"] = wh_loss

        halt_k = b15.halt(h_k)
        halt_hist.append(halt_k)
        step_record.update({"halt_k": halt_k, "h_k": h_k.tolist()})
        per_step.append(step_record)

        if halt_k >= HALT_THRESHOLD:
            stop_reason, k_stop = "H1", k
            break

        if k == k_loop:
            stop_reason, k_stop = "H3", k
            break

        q_k, _g_k = b15.mix(q_k, p_k, m_t=stats["last_m_t"], update=update_wg)

    if train_wp_opt is not None and teach and y is not None and last_logits is not None:
        loss = F.cross_entropy(last_logits, torch.tensor([y]))
        if ewc is not None:
            fisher = ewc["fisher"]
            theta_star = ewc["theta_star"]
            lam = ewc["lambda"]
            named = ewc["named_params"]
            ewc_pen = torch.zeros(())
            for n, f in fisher.items():
                p = named[n]
                ewc_pen = ewc_pen + (f * (p - theta_star[n]) ** 2).sum()
            loss = loss + lam * ewc_pen
        train_wp_opt.zero_grad(set_to_none=True)
        loss.backward()
        train_wp_opt.step()

    return {
        "k_stop": k_stop,
        "stop_reason": stop_reason,
        "halt_history": halt_hist,
        "final_logits": last_logits,
        "n_propositions": len(p_history),
        "per_step": per_step,
    }
