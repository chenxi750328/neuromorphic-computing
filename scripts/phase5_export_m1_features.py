#!/usr/bin/env python3
"""Phase5 · P5-3 感知特征向量导出（固定 dim=256 · 板无关）。

读 P5-2 PerceptionSNN（或随机初始化 smoke），对事件批次导出 feat →
`runs/m1_perception/features.npz` + `metrics.json`。

陈正共 · ChenZhengGong
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from phase5_event_loader import build_batch  # noqa: E402
from train_m1_perception_snn import PerceptionSNN  # noqa: E402

OUT_DIR = ROOT / "runs" / "m1_perception"
EVIDENCE = ROOT / "docs" / "phase5_poc_evidence" / "p5_3_feature_export.json"
FEAT_DIM = 256


@torch.no_grad()
def export_features(
    net: PerceptionSNN,
    spikes: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    x = torch.from_numpy(spikes.astype("float32")).to(device)
    _, feat = net(x)
    return feat.cpu().numpy().astype(np.float32), labels.astype(np.int64)


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase5 P5-3 feature export (陈正共)")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feat-dim", type=int, default=FEAT_DIM)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "mnist"))
    ap.add_argument(
        "--ckpt",
        default=str(OUT_DIR / "perception_snn_smoke.pt"),
        help="P5-2 checkpoint；缺失则随机权重仅 smoke",
    )
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    if args.feat_dim != FEAT_DIM:
        print(f"FAIL feat_dim must be {FEAT_DIM} (GWT-0 D 对齐)", file=sys.stderr)
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    batch = build_batch(
        data_dir=Path(args.data_dir), n=args.n, T=args.T, seed=args.seed, train=False
    )
    net = PerceptionSNN(feat_dim=args.feat_dim).to(device)
    ckpt_path = Path(args.ckpt)
    ckpt_loaded = False
    if ckpt_path.is_file():
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        net.load_state_dict(state)
        ckpt_loaded = True

    t0 = time.perf_counter()
    feats, labels = export_features(net, batch.spikes, batch.labels, device)
    wall_ms = (time.perf_counter() - t0) * 1000

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "features.npz"
    np.savez_compressed(npz_path, features=feats, labels=labels, feat_dim=args.feat_dim)

    ok = (
        feats.ndim == 2
        and feats.shape == (args.n, args.feat_dim)
        and labels.shape == (args.n,)
        and np.isfinite(feats).all()
        and float(np.linalg.norm(feats)) > 0.0
        and npz_path.is_file()
    )
    result = {
        "schema": "phase5-p5-3-feature-export-v1",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "agent": "ag-chenzhenggong",
        "ok": ok,
        "feat_dim": args.feat_dim,
        "n": args.n,
        "T": args.T,
        "shape": list(feats.shape),
        "mean_l2": float(np.linalg.norm(feats, axis=1).mean()),
        "ckpt_loaded": ckpt_loaded,
        "ckpt": str(ckpt_path) if ckpt_loaded else None,
        "npz": str(npz_path.relative_to(ROOT)),
        "wall_ms": round(wall_ms, 3),
        "board_independent": True,
        "aligns_gwt0_D": args.feat_dim == 256,
        "note": "P5-3 fixed-dim perception features for GWT M1→workspace",
    }
    metrics = out_dir / "metrics.json"
    metrics.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": ok, "shape": result["shape"], "npz": result["npz"]}, ensure_ascii=False))
    if args.gate and not ok:
        return 1
    return 0 if ok else (1 if args.gate else 0)


if __name__ == "__main__":
    raise SystemExit(main())
