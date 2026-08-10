#!/usr/bin/env python3
"""科普成片：脉冲神经网络如何「跑」——膜电位 + 脉冲栅格动画（陈正共）。

依赖：venv 内 matplotlib + 系统 ffmpeg。
输出：docs/科普/renders/snn_lif_run.{mp4,gif}（gitignore renders 大文件时可只交脚本+静帧）

用法：
  .venv/bin/python scripts/科普_snn_lif_animation.py
  .venv/bin/python scripts/科普_snn_lif_animation.py --gif
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "科普" / "renders"


def lif_step(v: np.ndarray, x: np.ndarray, *, alpha: float = 0.9, thresh: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """简单 LIF：v <- alpha*v + x；超阈放电并复位。"""
    v = alpha * v + x
    spikes = (v >= thresh).astype(np.float32)
    v = v * (1.0 - spikes)
    return v, spikes


def simulate(*, n_in: int = 16, n_hid: int = 8, T: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    # 输入：前半段「亮」像数字笔画，后半段变暗 —— 便于看出脉冲变稀
    base = rng.random(n_in) * 0.35 + 0.15
    w = rng.normal(0.0, 0.45, size=(n_hid, n_in)).astype(np.float32)
    v = np.zeros(n_hid, dtype=np.float32)
    v_hist = np.zeros((T, n_hid), dtype=np.float32)
    s_hist = np.zeros((T, n_hid), dtype=np.float32)
    x_hist = np.zeros((T, n_in), dtype=np.float32)
    for t in range(T):
        scale = 1.0 if t < T // 2 else 0.35
        x = (rng.random(n_in) < base * scale).astype(np.float32)
        x_hist[t] = x
        cur = w @ x
        v, spk = lif_step(v, cur)
        v_hist[t] = v
        s_hist[t] = spk
    return x_hist, v_hist, s_hist


def render_mp4(*, gif: bool, fps: int = 8) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    x_hist, v_hist, s_hist = simulate()
    T, n_hid = v_hist.shape
    n_in = x_hist.shape[1]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), constrained_layout=True)
    fig.suptitle("How an SNN runs: input spikes → membrane → output spikes", fontsize=13)

    ax0, ax1, ax2 = axes
    im0 = ax0.imshow(x_hist[0:1].T, aspect="auto", cmap="Greys", vmin=0, vmax=1, origin="lower")
    ax0.set_ylabel("input neuron")
    ax0.set_title("Input spikes over time (white = spike)")

    lines = []
    for i in range(n_hid):
        (ln,) = ax1.plot([], [], lw=1.2)
        lines.append(ln)
    ax1.axhline(1.0, color="red", ls="--", lw=1, label="threshold")
    ax1.set_xlim(0, T - 1)
    ax1.set_ylim(-0.05, 1.35)
    ax1.set_ylabel("V membrane")
    ax1.set_title("Hidden LIF: integrate to threshold → spike & reset")
    ax1.legend(loc="upper right", fontsize=8)

    im2 = ax2.imshow(np.zeros((n_hid, 1)), aspect="auto", cmap="hot", vmin=0, vmax=1, origin="lower")
    ax2.set_ylabel("hidden neuron")
    ax2.set_xlabel("timestep t")
    ax2.set_title("Output spike raster (accumulates)")

    spk_canvas = np.zeros((n_hid, T), dtype=np.float32)

    def init():
        return [im0, im2, *lines]

    def update(t: int):
        # 输入：最近窗口
        win = x_hist[max(0, t - 12) : t + 1].T
        im0.set_data(win)
        for i, ln in enumerate(lines):
            ln.set_data(np.arange(t + 1), v_hist[: t + 1, i])
        spk_canvas[:, t] = s_hist[t]
        im2.set_data(spk_canvas[:, : t + 1])
        im2.set_extent((0, t + 1, 0, n_hid))
        return [im0, im2, *lines]

    anim = animation.FuncAnimation(fig, update, frames=T, init_func=init, blit=False, interval=1000 // fps)

    mp4 = OUT_DIR / "snn_lif_run.mp4"
    # Pillow writer → gif；ffmpeg writer → mp4
    if gif:
        out = OUT_DIR / "snn_lif_run.gif"
        anim.save(out, writer="pillow", fps=fps)
    else:
        try:
            anim.save(mp4, writer="ffmpeg", fps=fps, dpi=120)
            out = mp4
        except Exception:
            out = OUT_DIR / "snn_lif_run.gif"
            anim.save(out, writer="pillow", fps=fps)
    # 静帧封面
    still = OUT_DIR / "snn_lif_run_still.png"
    update(T - 1)
    fig.savefig(still, dpi=140)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args()
    out = render_mp4(gif=args.gif, fps=args.fps)
    print(f"OK wrote {out}")
    print(f"still {OUT_DIR / 'snn_lif_run_still.png'}")
    # 工具链自检
    ff = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    print("ffmpeg", "OK" if ff.returncode == 0 else "MISSING")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
