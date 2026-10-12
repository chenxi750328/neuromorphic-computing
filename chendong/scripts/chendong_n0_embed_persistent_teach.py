#!/usr/bin/env python3
"""字向量 N0 跨进程接着训。

chendong_n0_train.py 只出三数 JSON，不存网。哈希小网已有
chendong_n0_persistent_teach.py。本文件对 EmbedLifReadout 做同一件事。

--protocol naive：20 条一起刷 1 遍（对照）。
--protocol ewc：已批两阶段。进程1教前10并算 Fisher；进程2冻旧行、
只教后10、EWC，不回放前10。不是官方 G4 门，不翻 hasNeuralSubstrate。
不改 s5_encode.py / s5_substrate.py / s5_slow_fast.py / chendong_pack_jia.py。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch

from _paths import DATA, OUTBOX
from chendong_exam_facts import _facts
from chendong_g3_evidence_tag import resolve_g3_evidence_tag
from chendong_n0_train import (
    LAMBDA_EWC,
    OLD_ROWS,
    _acc_embed,
    _compute_fisher,
    _train_embed,
    _train_embed_ewc,
)
from s5_checkpoint import load_body, save_body, weight_digest
from s5_embed_readout import EmbedLifReadout
from s5_vocab import Vocab, VOCAB_PATH, build_vocab

DEFAULT_CKPT = DATA / "body/n0-embed-persistent.pt"
DEFAULT_EWC_CKPT = DATA / "body/n0-embed-ewc-persistent.pt"
CURVE = DATA / "n0-embed-persistent-curve.jsonl"
EWC_CURVE = DATA / "n0-embed-ewc-curve.jsonl"


def embed_acc_dest(outbox: Path, tag: str, acc_label: str = "") -> Path:
    """acc-only 落点跟 G3 证据日 tag，禁止用日历日另起一份。"""
    suffix = f"-{acc_label}" if acc_label else ""
    return outbox / f"n0-embed-acc-{tag}{suffix}.json"


N_CLS = 20
EPOCHS_PER_CALL = 1
LR = 3e-3


def _seed(explicit: int | None = None) -> int:
    """首次建网的随机种子。默认 0（官方既有行为）；`N0_SEED` 可覆盖做多种子旁证。"""
    if explicit is not None:
        return int(explicit)
    return int(os.environ.get("N0_SEED", "0"))


def _vocab() -> Vocab:
    if VOCAB_PATH.is_file():
        blob = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        return Vocab.from_json(blob)
    return build_vocab()


def run_one_process(ckpt_path: Path, epochs: int = EPOCHS_PER_CALL, seed: int | None = None) -> dict:
    rows = _facts()
    vocab = _vocab()
    net = EmbedLifReadout(vocab, d_h=64, n_cls=N_CLS, t=8, beta=0.9)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    is_first_ever = not Path(ckpt_path).is_file()
    if is_first_ever:
        torch.manual_seed(_seed(seed))
        net = EmbedLifReadout(vocab, d_h=64, n_cls=N_CLS, t=8, beta=0.9)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        step_before = 0
    else:
        step_before, _meta = load_body(ckpt_path, net, opt)
    digest_before = weight_digest(net)
    exam_before = _acc_embed(net, rows, "exam")
    _train_embed(net, opt, rows, "teach", epochs)
    exam_after = _acc_embed(net, rows, "exam")
    digest_after = weight_digest(net)
    step_after = step_before + epochs * len(rows)
    save_body(
        ckpt_path,
        net,
        opt,
        step_after,
        meta={"encode": "char-vocab-idf", "n_cls": N_CLS, "vocab_size": vocab.size},
    )
    return {
        "is_first_ever_process": is_first_ever,
        "step_before": step_before,
        "step_after": step_after,
        "weight_digest_before": digest_before,
        "weight_digest_after": digest_after,
        "weight_changed_this_process": digest_before != digest_after,
        "exam_before": exam_before,
        "exam_after": exam_after,
        "n_facts": len(rows),
        "vocab_size": vocab.size,
        "ckpt": str(ckpt_path),
        "protocol": "naive",
    }


def _ewc_sidecar(ckpt_path: Path) -> Path:
    return Path(str(ckpt_path) + ".ewc.pt")


def _fc2_old_rows_digest(net: EmbedLifReadout) -> str:
    w = net.fc2.weight.detach()[:10].cpu().contiguous().numpy().tobytes()
    b = net.fc2.bias.detach()[:10].cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(w + b).hexdigest()[:16]


def _load_ewc_state(ckpt_path: Path) -> dict:
    side = _ewc_sidecar(ckpt_path)
    if not side.is_file():
        return {}
    return torch.load(side, map_location="cpu", weights_only=False)


def _save_ewc_state(ckpt_path: Path, payload: dict) -> None:
    side = _ewc_sidecar(ckpt_path)
    side.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, side)


def _fresh_net(vocab: Vocab) -> tuple[EmbedLifReadout, torch.optim.Optimizer]:
    net = EmbedLifReadout(vocab, d_h=64, n_cls=N_CLS, t=8, beta=0.9)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    return net, opt


def _zero_frozen_fc2_moments(opt: torch.optim.Optimizer, net: EmbedLifReadout) -> None:
    """冻行钉死：清掉 Adam 对第 0–9 行的动量，避免 hook 清梯度后仍被旧动量改权。"""
    for param, sl in (
        (net.fc2.weight, slice(0, 10)),
        (net.fc2.bias, slice(0, 10)),
    ):
        state = opt.state.get(param)
        if not state:
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key][sl] = 0


def run_acc_only(ckpt_path: Path) -> dict:
    """只载入检查点跑 20 题考试，不训练、不存盘。"""
    rows = _facts()
    first, second = rows[:10], rows[10:]
    vocab = _vocab()
    if not ckpt_path.is_file():
        raise SystemExit(f"missing ckpt: {ckpt_path}")
    net, opt = _fresh_net(vocab)
    step, meta = load_body(ckpt_path, net, opt)
    digest = weight_digest(net)
    exam_all = _acc_embed(net, rows, "exam")
    return {
        "acc_only": True,
        "weight_changed_this_process": False,
        "step": step,
        "weight_digest": digest,
        "exam_before": exam_all,
        "exam_after": exam_all,
        "exam_first": _acc_embed(net, first, "exam"),
        "exam_second": _acc_embed(net, second, "exam"),
        "retest_first": _acc_embed(net, first, "exam"),
        "replayed_first_ten": False,
        "n_facts": len(rows),
        "vocab_size": vocab.size,
        "ckpt": str(ckpt_path),
        "encode_meta": meta,
    }


def run_ewc_phase(ckpt_path: Path, epochs: int = EPOCHS_PER_CALL, seed: int | None = None) -> dict:
    """跨进程拆开官方两阶段：1=前10+Fisher，2=冻旧行+后10+EWC，不回放。"""
    rows = _facts()
    first, second = rows[:10], rows[10:]
    vocab = _vocab()
    ewc_state = _load_ewc_state(ckpt_path)
    phase_done = int(ewc_state.get("phase_done") or 0)
    is_first_ever = not Path(ckpt_path).is_file()

    if phase_done >= 2 and Path(ckpt_path).is_file():
        net, opt = _fresh_net(vocab)
        step_before, _meta = load_body(ckpt_path, net, opt)
        digest = weight_digest(net)
        exam_all = _acc_embed(net, rows, "exam")
        return {
            "is_first_ever_process": False,
            "already_done": True,
            "phase": 2,
            "step_before": step_before,
            "step_after": step_before,
            "weight_digest_before": digest,
            "weight_digest_after": digest,
            "weight_changed_this_process": False,
            "exam_before": exam_all,
            "exam_after": exam_all,
            "exam_first": _acc_embed(net, first, "exam"),
            "exam_second": _acc_embed(net, second, "exam"),
            "retest_first": _acc_embed(net, first, "exam"),
            "trained_label_lo": None,
            "trained_label_hi": None,
            "replayed_first_ten": False,
            "n_facts": len(rows),
            "vocab_size": vocab.size,
            "ckpt": str(ckpt_path),
            "protocol": "ewc",
            "lambda_ewc": LAMBDA_EWC,
        }

    if phase_done < 1:
        torch.manual_seed(_seed(seed))
        net, opt = _fresh_net(vocab)
        step_before = 0
        digest_before = weight_digest(net)
        exam_before = _acc_embed(net, first, "exam")
        _train_embed(net, opt, first, "teach", epochs)
        fisher = _compute_fisher(net, first, "teach")
        theta_star = {
            n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad
        }
        exam_first = _acc_embed(net, first, "exam")
        digest_after = weight_digest(net)
        step_after = step_before + epochs * len(first)
        save_body(
            ckpt_path,
            net,
            opt,
            step_after,
            meta={
                "encode": "char-vocab-idf",
                "n_cls": N_CLS,
                "vocab_size": vocab.size,
                "protocol": "ewc",
                "phase_done": 1,
            },
        )
        _save_ewc_state(
            ckpt_path,
            {
                "phase_done": 1,
                "fisher": {k: v.detach().cpu() for k, v in fisher.items()},
                "theta_star": {k: v.detach().cpu() for k, v in theta_star.items()},
                "lambda_ewc": LAMBDA_EWC,
            },
        )
        return {
            "is_first_ever_process": is_first_ever,
            "already_done": False,
            "phase": 1,
            "step_before": step_before,
            "step_after": step_after,
            "weight_digest_before": digest_before,
            "weight_digest_after": digest_after,
            "weight_changed_this_process": digest_before != digest_after,
            "exam_before": exam_before,
            "exam_after": exam_first,
            "exam_first": exam_first,
            "trained_label_lo": 0,
            "trained_label_hi": 9,
            "replayed_first_ten": False,
            "n_facts": len(rows),
            "vocab_size": vocab.size,
            "ckpt": str(ckpt_path),
            "protocol": "ewc",
            "lambda_ewc": LAMBDA_EWC,
        }

    net, opt = _fresh_net(vocab)
    step_before, _meta = load_body(ckpt_path, net, opt)
    _zero_frozen_fc2_moments(opt, net)
    digest_before = weight_digest(net)
    exam_before_all = _acc_embed(net, rows, "exam")
    old_before = _fc2_old_rows_digest(net)
    fisher = {k: v.clone() for k, v in ewc_state["fisher"].items()}
    theta_star = {k: v.clone() for k, v in ewc_state["theta_star"].items()}
    net.freeze_fc2_rows(OLD_ROWS)
    _train_embed_ewc(net, opt, second, "teach", epochs, fisher, theta_star, LAMBDA_EWC)
    old_after = _fc2_old_rows_digest(net)
    exam_second = _acc_embed(net, second, "exam")
    retest_first = _acc_embed(net, first, "exam")
    exam_after_all = _acc_embed(net, rows, "exam")
    digest_after = weight_digest(net)
    step_after = step_before + epochs * len(second)
    save_body(
        ckpt_path,
        net,
        opt,
        step_after,
        meta={
            "encode": "char-vocab-idf",
            "n_cls": N_CLS,
            "vocab_size": vocab.size,
            "protocol": "ewc",
            "phase_done": 2,
        },
    )
    _save_ewc_state(
        ckpt_path,
        {
            "phase_done": 2,
            "fisher": {k: v.detach().cpu() for k, v in fisher.items()},
            "theta_star": {k: v.detach().cpu() for k, v in theta_star.items()},
            "lambda_ewc": LAMBDA_EWC,
        },
    )
    return {
        "is_first_ever_process": False,
        "already_done": False,
        "phase": 2,
        "step_before": step_before,
        "step_after": step_after,
        "weight_digest_before": digest_before,
        "weight_digest_after": digest_after,
        "weight_changed_this_process": digest_before != digest_after,
        "exam_before": exam_before_all,
        "exam_after": exam_after_all,
        "exam_first": retest_first,
        "exam_second": exam_second,
        "retest_first": retest_first,
        "fc2_old_rows_digest_before": old_before,
        "fc2_old_rows_digest_after": old_after,
        "trained_label_lo": 10,
        "trained_label_hi": 19,
        "replayed_first_ten": False,
        "n_facts": len(rows),
        "vocab_size": vocab.size,
        "ckpt": str(ckpt_path),
        "protocol": "ewc",
        "lambda_ewc": LAMBDA_EWC,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="字向量 N0 跨进程接着训")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--epochs", type=int, default=EPOCHS_PER_CALL)
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--protocol", choices=("naive", "ewc"), default="ewc")
    ap.add_argument("--seed", type=int, default=None, help="首次建网种子；默认取 N0_SEED，否则 0")
    ap.add_argument(
        "--acc-only",
        action="store_true",
        help="只读考试准确率，不训练、不写检查点、不追加 curve",
    )
    ap.add_argument("--acc-label", default="", help="--acc-only 时 outbox 文件名后缀")
    ap.add_argument("--tag", default=None, help="acc-only 证据日 tag；默认跟 resolve_g3_evidence_tag")
    args = ap.parse_args()
    ckpt_path = Path(args.ckpt or (DEFAULT_EWC_CKPT if args.protocol == "ewc" else DEFAULT_CKPT))
    side = _ewc_sidecar(ckpt_path)
    if args.acc_only:
        root = Path(__file__).resolve().parents[2]
        tag = args.tag or resolve_g3_evidence_tag(root)
        result = run_acc_only(ckpt_path)
        payload = {
            "schema": f"chendong-n0-embed-acc-{tag}",
            "ok": True,
            "has_neural_substrate": False,
            "object": "N0-embed",
            "note": "只读字向量检查点 20 题考试。不训练、不存盘。推进面，不是官方门。",
            **result,
            "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
        }
        OUTBOX.mkdir(parents=True, exist_ok=True)
        dest = embed_acc_dest(OUTBOX, tag, args.acc_label)
        dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if args.reset:
        if ckpt_path.is_file():
            ckpt_path.unlink()
        if side.is_file():
            side.unlink()
    if args.protocol == "ewc":
        result = run_ewc_phase(ckpt_path, args.epochs, seed=args.seed)
        out_name = "n0-embed-ewc-teach-latest.json"
        curve = EWC_CURVE
        note = "字向量网跨进程两阶段：旧行冻结+EWC。不是官方门，不翻基底。"
        schema = "chendong-n0-embed-ewc-teach-v0"
    else:
        result = run_one_process(ckpt_path, args.epochs, seed=args.seed)
        out_name = "n0-embed-persistent-teach-latest.json"
        curve = CURVE
        note = "字向量网跨进程接着训（naive 20条）。不是官方门，不翻基底。"
        schema = "chendong-n0-embed-persistent-teach-v0"
    payload = {
        "schema": schema,
        "ok": True,
        "has_neural_substrate": False,
        "object": "N0-embed",
        "note": note,
        **result,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    (OUTBOX / out_name).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    curve.parent.mkdir(parents=True, exist_ok=True)
    with curve.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
