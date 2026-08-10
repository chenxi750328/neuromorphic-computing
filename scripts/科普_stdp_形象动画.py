#!/usr/bin/env python3
"""科普成片：STDP 原理形象动画（门铃戏）——陈正共。

核心画面（不讲公式）：
  前突触先响 → 后突触后响 → 连接变粗（LTP）
  后突触先响 → 前突触后响 → 连接变细（LTD）
底部附 Δt→Δw 曲线小窗，只作「时序决定增减」的视觉锚。

用法：
  .venv/bin/python scripts/科普_stdp_形象动画.py
  .venv/bin/python scripts/科普_stdp_形象动画.py --gif
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "科普" / "renders"


def _setup_cn_font():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "WenQuanYi Micro Hei",
        "SimHei",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    # TTC path fallback
    for path in (
        "/home/cx/.local/share/fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        p = Path(path)
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
            prop = font_manager.FontProperties(fname=str(p))
            plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return prop.get_name()
    return None


def stdp_dw(dt: float, *, A_plus: float = 1.0, A_minus: float = 1.0, tau: float = 20.0) -> float:
    """经典指数 STDP：dt = t_post - t_pre。"""
    if dt >= 0:
        return A_plus * np.exp(-dt / tau)
    return -A_minus * np.exp(dt / tau)


def build_timeline(*, fps: int = 10):
    """返回每帧状态列表。"""
    frames = []
    # 片头标题
    for i in range(fps * 2):
        frames.append(
            {
                "scene": "title",
                "w": 0.45,
                "pre_flash": 0.0,
                "post_flash": 0.0,
                "caption": "STDP：谁先响、谁后响 —— 决定连接变粗还是变细",
                "dt_mark": None,
                "dw_mark": None,
                "badge": "",
            }
        )

    def episode(*, name: str, pre_first: bool, w0: float, w1: float, caption_ok: str, badge: str):
        # 静息
        for _ in range(fps):
            frames.append(
                {
                    "scene": "play",
                    "w": w0,
                    "pre_flash": 0.0,
                    "post_flash": 0.0,
                    "caption": "两盏「门铃」= 前突触 / 后突触；中间绳子 = 突触强度",
                    "dt_mark": None,
                    "dw_mark": None,
                    "badge": name,
                }
            )
        # 第一次放电
        first, second = ("pre", "post") if pre_first else ("post", "pre")
        for k in range(fps):
            flash = max(0.0, 1.0 - k / max(1, fps - 1))
            frames.append(
                {
                    "scene": "play",
                    "w": w0,
                    "pre_flash": flash if first == "pre" else 0.0,
                    "post_flash": flash if first == "post" else 0.0,
                    "caption": "先响的这一侧放电…",
                    "dt_mark": None,
                    "dw_mark": None,
                    "badge": name,
                }
            )
        # 间隔（体现时序）
        for _ in range(int(fps * 0.6)):
            frames.append(
                {
                    "scene": "play",
                    "w": w0,
                    "pre_flash": 0.0,
                    "post_flash": 0.0,
                    "caption": "隔一小会儿…（时序窗口）",
                    "dt_mark": None,
                    "dw_mark": None,
                    "badge": name,
                }
            )
        # 第二次放电
        for k in range(fps):
            flash = max(0.0, 1.0 - k / max(1, fps - 1))
            frames.append(
                {
                    "scene": "play",
                    "w": w0,
                    "pre_flash": flash if second == "pre" else 0.0,
                    "post_flash": flash if second == "post" else 0.0,
                    "caption": "后响的这一侧放电…",
                    "dt_mark": None,
                    "dw_mark": None,
                    "badge": name,
                }
            )
        # 权重变化动画
        dt = 12.0 if pre_first else -12.0
        dw = stdp_dw(dt)
        n = fps * 2
        for i in range(n):
            a = (i + 1) / n
            w = w0 + (w1 - w0) * a
            frames.append(
                {
                    "scene": "play",
                    "w": w,
                    "pre_flash": 0.0,
                    "post_flash": 0.0,
                    "caption": caption_ok,
                    "dt_mark": dt,
                    "dw_mark": dw,
                    "badge": badge,
                }
            )
        # 定格
        for _ in range(fps * 2):
            frames.append(
                {
                    "scene": "play",
                    "w": w1,
                    "pre_flash": 0.0,
                    "post_flash": 0.0,
                    "caption": caption_ok,
                    "dt_mark": dt,
                    "dw_mark": dw,
                    "badge": badge,
                }
            )

    episode(
        name="场景 1 · 先来后到",
        pre_first=True,
        w0=0.35,
        w1=0.85,
        caption_ok="前先、后后 → 绳子变粗变亮（LTP 增强）",
        badge="LTP · 加强",
    )
    episode(
        name="场景 2 · 次序反了",
        pre_first=False,
        w0=0.85,
        w1=0.25,
        caption_ok="后先、前后 → 绳子变细变暗（LTD 减弱）",
        badge="LTD · 减弱",
    )

    # 结尾
    for _ in range(fps * 3):
        frames.append(
            {
                "scene": "end",
                "w": 0.55,
                "pre_flash": 0.0,
                "post_flash": 0.0,
                "caption": "一句话：不是「脉冲多就强」，而是「相对时序」决定增减",
                "dt_mark": None,
                "dw_mark": None,
                "badge": "STDP",
            }
        )
    return frames


def render(*, gif: bool, fps: int = 10) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch

    _setup_cn_font()
    frames = build_timeline(fps=fps)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(11, 6.2), facecolor="#0f1419")
    # 主戏 + 底部曲线
    ax = fig.add_axes([0.06, 0.28, 0.88, 0.62])
    ax_c = fig.add_axes([0.12, 0.07, 0.50, 0.16])
    ax_cap = fig.add_axes([0.06, 0.88, 0.88, 0.10])
    for a in (ax, ax_c, ax_cap):
        a.set_facecolor("#0f1419")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax_cap.set_xlim(0, 1)
    ax_cap.set_ylim(0, 1)

    # STDP 曲线背景
    dts = np.linspace(-60, 60, 400)
    dws = np.array([stdp_dw(float(d)) for d in dts])
    ax_c.set_xlim(-60, 60)
    ax_c.set_ylim(-1.15, 1.15)
    ax_c.axhline(0, color="#5a6570", lw=0.8)
    ax_c.axvline(0, color="#5a6570", lw=0.8)
    ax_c.plot(dts, dws, color="#7ec8e3", lw=1.8)
    ax_c.fill_between(dts, dws, 0, where=dws > 0, color="#3d9a6a", alpha=0.25)
    ax_c.fill_between(dts, dws, 0, where=dws < 0, color="#c45c5c", alpha=0.25)
    ax_c.text(35, 0.75, "增强", color="#7dcea0", fontsize=9)
    ax_c.text(-50, -0.9, "减弱", color="#e8a0a0", fontsize=9)
    ax_c.text(0.5, -1.05, "Δt = 后 − 前", color="#9aa4ad", fontsize=8, ha="center", transform=ax_c.transData)
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_color("#3a4550")
    ax_c.tick_params(colors="#7a8792", labelsize=7)
    ax_c.set_xticks([-40, 0, 40])
    ax_c.set_yticks([])

    caption = ax_cap.text(0.5, 0.45, "", ha="center", va="center", color="#f0f3f5", fontsize=14)
    badge = ax.text(5.0, 5.55, "", ha="center", va="center", color="#f5d76e", fontsize=13, fontweight="bold")

    pre = Circle((2.2, 3.0), 0.85, facecolor="#2a4a6a", edgecolor="#8ecae6", lw=2.5, zorder=3)
    post = Circle((7.8, 3.0), 0.85, facecolor="#2a4a6a", edgecolor="#8ecae6", lw=2.5, zorder=3)
    ax.add_patch(pre)
    ax.add_patch(post)
    pre_lab = ax.text(2.2, 3.0, "前\n突触", ha="center", va="center", color="#e8f1f8", fontsize=12, zorder=4)
    post_lab = ax.text(7.8, 3.0, "后\n突触", ha="center", va="center", color="#e8f1f8", fontsize=12, zorder=4)
    pre_bell = ax.text(2.2, 1.65, "叮", ha="center", va="center", color="#9ad0ea", fontsize=16, zorder=4)
    post_bell = ax.text(7.8, 1.65, "叮", ha="center", va="center", color="#9ad0ea", fontsize=16, zorder=4)

    rope = ax.plot([3.1, 6.9], [3.0, 3.0], color="#f0c14b", lw=4, solid_capstyle="round", zorder=2)[0]
    w_txt = ax.text(5.0, 3.55, "", ha="center", va="bottom", color="#f5e6b8", fontsize=11, zorder=5)

    mark = ax_c.plot([], [], "o", color="#ffe566", ms=9, zorder=5)[0]
    title_box = FancyBboxPatch(
        (1.2, 2.2),
        7.6,
        1.8,
        boxstyle="round,pad=0.2,rounding_size=0.3",
        facecolor="#1a2330",
        edgecolor="#4a90a4",
        lw=2,
        zorder=6,
        visible=False,
    )
    ax.add_patch(title_box)
    title_txt = ax.text(5.0, 3.1, "", ha="center", va="center", color="#eaf2f7", fontsize=15, zorder=7)

    def draw(fr: dict):
        scene = fr["scene"]
        w = float(fr["w"])
        lw = 2.5 + w * 14.0
        alpha = 0.35 + w * 0.65
        color = (0.94, 0.76, 0.29, alpha) if w >= 0.5 else (0.75, 0.55, 0.25, alpha)
        rope.set_linewidth(lw)
        rope.set_color(color)
        w_txt.set_text(f"突触强度  {w:.2f}")

        # flash rings via edgecolor + facecolor
        pf, qf = fr["pre_flash"], fr["post_flash"]
        pre.set_facecolor((0.25 + 0.55 * pf, 0.55 + 0.35 * pf, 0.35 + 0.2 * pf))
        post.set_facecolor((0.25 + 0.55 * qf, 0.55 + 0.35 * qf, 0.35 + 0.2 * qf))
        pre.set_radius(0.85 + 0.12 * pf)
        post.set_radius(0.85 + 0.12 * qf)
        pre_bell.set_alpha(0.35 + 0.65 * max(pf, 0.15))
        post_bell.set_alpha(0.35 + 0.65 * max(qf, 0.15))

        caption.set_text(fr["caption"])
        badge.set_text(fr.get("badge") or "")

        if fr["dt_mark"] is not None:
            mark.set_data([fr["dt_mark"]], [fr["dw_mark"]])
        else:
            mark.set_data([], [])

        show_title = scene in ("title", "end")
        title_box.set_visible(show_title)
        if scene == "title":
            title_txt.set_text("STDP 形象科普\n脉冲时序依赖可塑性")
            for art in (pre, post, rope, pre_lab, post_lab, pre_bell, post_bell, w_txt):
                art.set_visible(False)
        elif scene == "end":
            title_txt.set_text("记住：相对时序 → 增强或减弱\n（Hebbian / STDP 族学习的核心直觉）")
            for art in (pre, post, rope, pre_lab, post_lab, pre_bell, post_bell, w_txt):
                art.set_visible(False)
        else:
            title_txt.set_text("")
            for art in (pre, post, rope, pre_lab, post_lab, pre_bell, post_bell, w_txt):
                art.set_visible(True)

        return [rope, pre, post, caption, badge, mark, title_box, title_txt, w_txt]

    still = OUT_DIR / "stdp_形象_still.png"
    # mid LTP hold frame as poster
    mid = next(i for i, fr in enumerate(frames) if fr.get("badge") == "LTP · 加强" and fr["dt_mark"] is not None)
    draw(frames[mid])
    fig.savefig(still, dpi=120, facecolor=fig.get_facecolor())

    tmp = OUT_DIR / "_stdp_frames"
    tmp.mkdir(exist_ok=True)
    for i, fr in enumerate(frames):
        draw(fr)
        fig.savefig(tmp / f"f{i:04d}.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)

    if gif:
        out = OUT_DIR / "stdp_形象.gif"
        # assemble gif via pillow from frames
        from PIL import Image

        imgs = [Image.open(tmp / f"f{i:04d}.png") for i in range(len(frames))]
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=1000 // fps, loop=0)
        for p in tmp.glob("*.png"):
            p.unlink()
        tmp.rmdir()
        return out

    out = OUT_DIR / "stdp_形象.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(tmp / "f%04d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    for p in tmp.glob("*.png"):
        p.unlink()
    tmp.rmdir()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()
    out = render(gif=args.gif, fps=args.fps)
    print(out)


if __name__ == "__main__":
    main()
