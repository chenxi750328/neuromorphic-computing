#!/usr/bin/env python3
"""N0 真实 20 条事实 · 两方案并行同预算复跑（TSK-DEL-1147）

三组：甲（三层拆开）/ 乙（存算一体）/ 基线（无记忆循环前馈）。
同考卷（20 条真实事实）· 同种子集 [0,1,2] · 同预算（epoch / 参数 / 训练样本数 / 种子集）。
CPU-only；固定随机种子；结果可复现（重跑逐字节一致）。

复现：
    .venv/bin/python docs/ops/n0_two_arm/n0_two_arm_rerun.py \
        --out docs/ops/n0_two_arm/n0_two_arm_rerun_result.json
输出字段对齐 TSK-DEL-1144 §2 M1–M6，并与 TSK-DEL-1145 最小实验同口径。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n0_two_arm_impl as impl  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default=str(impl.DEFAULT_FACTS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    torch.set_num_threads(1)  # 确定性（CPU 线程数固定）
    torch.manual_seed(0)

    facts = impl.load_facts(args.facts)
    data = impl.build_data(facts)

    enc_params = sum(p.numel() for p in impl.PosEncoder(len(data["vocab"]), d=impl.D, lmax=data["lmax"]).parameters())
    arm_params = {"A": impl.K * impl.D + impl.K * impl.D,
                  "B": impl.D * impl.D + impl.K * impl.D,
                  "BASE": impl.D * impl.D + impl.K * impl.D}

    out = {
        "meta": {
            "task": "TSK-DEL-1147",
            "ruling": "TSK-DEC-1041 option C",
            "repro_command": ".venv/bin/python docs/ops/n0_two_arm/n0_two_arm_rerun.py --out docs/ops/n0_two_arm/n0_two_arm_rerun_result.json",
            "facts": {"path": "chendong/data/exam-facts-v0.jsonl", "n": len(facts),
                      "sha256": impl.facts_sha256(args.facts),
                      "expected_sha256": impl.EXPECTED_FACTS_SHA256,
                      "note": "20 条基线事实只读；loader 先校验硬编码 sha256，不匹配即拒跑（TSK-DEL-1149）"},
            "hardening": "TSK-DEL-1149：load_facts sha256 断言 + 哈希入库（meta.facts.sha256/README）+ git 跟踪基线；读数不变",
            "schemes": {
                "A": "三层拆开：输入层(位置编码) / 记忆层(原型库 P + 吸引子联想召回 2 步) / 决策层(读出头 R)",
                "B": "存算一体（算法结构口径，非硬件忆阻器）：输入层 / 同一张网 W 的动力学(8 拍) / 读出头 R",
                "BASE": "无记忆循环基线：输入层 / 单次前馈 W1 / 读出头 R",
            },
            "budget": {
                "epochs": impl.EPOCHS,
                "seeds": impl.SEEDS,
                "lr": impl.LR, "batch": impl.BATCH, "optimizer": "Adam",
                "d": impl.D, "K": impl.K, "lmax": data["lmax"],
                "steps_max": impl.STEPS, "A_alpha": impl.A_ALPHA, "A_memory_steps": impl.A_STEPS,
                "vocab": len(data["vocab"]),
                "encoder_params": enc_params,
                "memory_or_compute_params": arm_params,
                "total_trainable_params": {k: enc_params + v for k, v in arm_params.items()},
                "train_samples": {
                    "M1-M4_shared_run": len(data["train_shared"]),
                    "M5_phase1": len(data["m5_first"]),
                    "M5_phase2": len(data["m5_last"]),
                },
            },
            "data_counts": {
                "rows_teach": len(data["rows_teach"]), "rows_exam": len(data["rows_exam"]),
                "train_shared": len(data["train_shared"]),
                "te_mask25": len(data["te_mask25"]), "te_mask50": len(data["te_mask50"]),
                "te_noise": len(data["te_noise"]), "te_exam_mask25": len(data["te_exam_mask25"]),
                "wo_pairs": len(data["wo_pairs"]),
            },
            "notes": [
                "20 条真实事实做 20 类判定（label 0..19），label 与答案字符串一一对应，故『判对 label』等价『答对答案』。",
                "同预算四格由本 JSON meta.budget 给出；三组 total_trainable_params 逐格相等。",
                "M1 遮挡（遮挡比例对齐最小实验：约 1/4 与 1/2）：训练遮位置 i%4==1/2；测试遮 i%4==0（留出，约25%）、i%2==0（约50%）、i%4==0 换错字、换问法 i%4==1 遮挡（约25%）。",
                "M3 词序：真句 vs 交换相邻异字（同字多重集，每句最多 4 个交换位），表示取输入层 enc；探测=原序/异序二分类（最后 1 个交换位留出测试，其余训）；词袋对照=一热词袋。",
                "M4 跨句：上一句 = 同事实教句，经显式 IF-4 加性上下文通道（不走黑板槽；本实现无黑板）；对照=不带上一句、带错上一句（下一事实教句）。",
                "M5 时序协议单独跑：先教 label 0–9，再教 label 10–19；无 EWC、无 O9（与最小实验同口径）。",
                "M2 步数 = 概率 margin 首次 >= 0.5 的拍数；甲记忆层上限 2，乙动力学上限 8，基线单次前馈 1 步。",
                "种子间逐格相等 = 同一种子集 [0,1,2]、同数据顺序、同随机流（torch.manual_seed(seed)）；重跑逐字节一致。",
            ],
        },
        "seeds": {},
    }

    for seed in impl.SEEDS:
        out["seeds"][str(seed)] = impl.run_seed(seed, data)
    out["forgetting"] = {str(seed): impl.run_forgetting_seed(seed, data) for seed in impl.SEEDS}

    summary: dict = {}
    for arm in ("A", "B", "BASE"):
        s: dict = {}
        for key in ("teach_acc", "exam_acc", "M1_mask25", "M1_mask50", "M1_noise", "M1_exam_mask25",
                    "M4_exam_with_ctx", "M4_exam_without_ctx", "M4_exam_with_wrong_ctx", "M4_delta", "dead_class_rate"):
            s[key] = impl.agg([out["seeds"][str(sd)][arm][key] for sd in impl.SEEDS])
        for key in ("rep_dist", "rep_dist_bag", "rep_dist_min", "rep_dist_min_bag", "probe_acc", "probe_acc_bag"):
            s["M3_" + key] = impl.agg([out["seeds"][str(sd)][arm]["M3"][key] for sd in impl.SEEDS])
        s["proto_overlap_mean_cos"] = impl.agg(
            [out["seeds"][str(sd)][arm]["proto_overlap"]["overlap_mean_cos"] for sd in impl.SEEDS])
        for key in ("M2_margin_exam", "M2_margin_mask25"):
            s[key + "_raw_median"] = impl.agg([out["seeds"][str(sd)][arm][key]["median"] for sd in impl.SEEDS])
            s[key + "_prob_median"] = impl.agg([out["seeds"][str(sd)][arm][key]["prob_median"] for sd in impl.SEEDS])
        for key in ("M2_steps_exam", "M2_steps_mask25"):
            s[key + "_mean"] = impl.agg([out["seeds"][str(sd)][arm][key]["mean_steps"] for sd in impl.SEEDS])
            s[key + "_stopped_frac"] = impl.agg([out["seeds"][str(sd)][arm][key]["stopped_frac"] for sd in impl.SEEDS])
        summary[arm] = s

    m5: dict = {}
    for arm in ("A", "B", "BASE"):
        s5: dict = {}
        for key in ("first10_after_phase1", "last10_after_phase2", "first10_retest"):
            s5[key] = impl.agg([out["forgetting"][str(sd)][arm][key] for sd in impl.SEEDS])
        s5["old_weight_change"] = impl.agg(
            [list(out["forgetting"][str(sd)][arm]["old_weight_change"].values())[0] for sd in impl.SEEDS])
        m5[arm] = s5
    out["summary"] = {"M1_M4": summary, "M5": m5}

    txt = json.dumps(out, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
        print("wrote", args.out)
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
