#!/usr/bin/env python3
"""网络透视的通用层。

不导入任何一张具体的网。换网络时另写一个适配器，填同一份 JSON，再调用这里的渲染。

观测口用的是 PyTorch 自带的 ``register_forward_hook``（见 ``attach_taps``）。
流程图另外给出 Mermaid 文本，时间线另外给出 Chrome Trace，可用 Perfetto 打开。
这两样都是现成格式，不是这页私自定义的图。

用法::

    python net_inspect.py --trace trace.json --out index.html
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

SCHEMA = "net-inspect-v1"


def attach_taps(modules: dict, sink: list, max_numel: int = 4096) -> list:
    """在任意 ``nn.Module`` 上挂前向钩子。模块自己不用改。

    每来一次前向，``sink`` 追加一条 ``{name, out_shape, values 或 min/max/mean}``。
    返回的句柄用 ``detach_taps`` 摘掉。
    """

    def _one(name: str):
        def _hook(_module, _inputs, output) -> None:
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if not hasattr(tensor, "detach"):
                sink.append({"name": name, "error": "output is not a tensor"})
                return
            flat = tensor.detach().float().reshape(-1)
            rec = {
                "name": name,
                "out_shape": [int(n) for n in tensor.shape],
                "numel": int(flat.numel()),
            }
            if int(flat.numel()) <= max_numel:
                rec["values"] = [float(x) for x in flat.tolist()]
            else:
                rec["min"] = float(flat.min())
                rec["max"] = float(flat.max())
                rec["mean"] = float(flat.mean())
            if isinstance(output, (tuple, list)) and len(output) > 1:
                rest = []
                for part in output[1:]:
                    if not hasattr(part, "detach"):
                        continue
                    extra = part.detach().float().reshape(-1)
                    if int(extra.numel()) <= max_numel:
                        rest.append([float(x) for x in extra.tolist()])
                if rest:
                    rec["rest"] = rest
            sink.append(rec)

        return _hook

    handles = []
    for name, module in modules.items():
        handles.append(module.register_forward_hook(_one(name)))
    return handles


def detach_taps(handles: list) -> None:
    for handle in handles:
        handle.remove()


class Probe:
    """包住一个已有方法，记下返回值，用完再放回去。对象自己的代码不用改。"""

    def __init__(self) -> None:
        self.records: list[dict] = []
        self._restore: list[tuple] = []

    def method(self, obj, name: str, call: str | None = None, observe=None) -> "Probe":
        original = getattr(obj, name)
        sink = self.records
        label = call or f"{type(obj).__name__}.{name}"

        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            rec = {"call": label, "args": [_plain(item) for item in args], "result": _plain(result)}
            if observe is not None:
                rec["observe"] = _plain(observe(obj, result))
            sink.append(rec)
            return result

        setattr(obj, name, wrapped)
        self._restore.append((obj, name, original))
        return self

    def close(self) -> None:
        for obj, name, original in reversed(self._restore):
            setattr(obj, name, original)
        self._restore.clear()


def _tensor_brief(tensor) -> dict:
    flat = tensor.detach().float().reshape(-1)
    count = int(flat.numel())
    brief = {
        "shape": [int(n) for n in tensor.shape],
        "numel": count,
        "sum": float(flat.sum()),
        "l2": float(flat.norm()),
    }
    if count <= 4096:
        brief["values"] = [float(x) for x in flat.tolist()]
    return brief


def _plain(value):
    if hasattr(value, "detach") and hasattr(value, "shape"):
        return _tensor_brief(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return None


def validate_trace(doc: dict) -> list[str]:
    """缺字段就列出。渲染前必须先过这一关。"""
    errors: list[str] = []
    if doc.get("schema") != SCHEMA:
        errors.append(f"schema 必须是 {SCHEMA}")
    subject = doc.get("subject")
    if not isinstance(subject, dict) or not subject.get("name"):
        errors.append("subject.name 必填")
    arch = doc.get("architecture")
    nodes = arch.get("nodes") if isinstance(arch, dict) else None
    edges = arch.get("edges") if isinstance(arch, dict) else None
    if not nodes:
        errors.append("architecture.nodes 不能空")
    else:
        for node in nodes:
            if not node.get("id") or not node.get("title"):
                errors.append("每个节点要有 id 和 title")
                break
    if not isinstance(edges, list):
        errors.append("architecture.edges 必须是列表")
    flow = doc.get("flow")
    if not isinstance(flow, list) or not flow:
        errors.append("flow 不能空")
    scene = doc.get("scene")
    charts = scene.get("charts") if isinstance(scene, dict) else None
    if not charts:
        errors.append("scene.charts 不能空")
    dfx = doc.get("dfx")
    if not isinstance(dfx, dict) or not isinstance(dfx.get("rows"), list):
        errors.append("dfx.rows 必须是列表")
    cause = doc.get("cause")
    if not isinstance(cause, dict) or not isinstance(cause.get("closed"), bool):
        errors.append("cause.closed 必须是布尔值")
    elif not cause.get("observed") or not cause.get("mechanism") or not cause.get("open"):
        errors.append("cause 要有 observed、mechanism、open 三段")
    evidence = doc.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        errors.append("evidence 不能空")
    return errors


def mermaid_flowchart(doc: dict) -> str:
    """和页面上同一批节点、同一批连线。选择画成菱形，回路和没过的分支带标签。"""
    lines = ["flowchart TD"]
    for node in doc["architecture"]["nodes"]:
        label = f"{node['id']} {node['title']}".replace('"', "'")
        if node.get("kind") == "decision":
            lines.append(f'  {node["id"]}{{"{label}"}}')
        else:
            lines.append(f'  {node["id"]}["{label}"]')
    for edge in doc["architecture"]["edges"]:
        label = str(edge.get("label") or "").replace('"', "'")
        if label:
            lines.append(f'  {edge["src"]} -->|{label}| {edge["dst"]}')
        else:
            lines.append(f'  {edge["src"]} --> {edge["dst"]}')
    return "\n".join(lines)


def to_chrome_trace(doc: dict) -> dict:
    """Chrome Trace Event。Perfetto 或 chrome://tracing 能打开。"""
    events = []
    lanes: dict[str, int] = {}
    for ev in doc.get("timeline") or []:
        name = str(ev["name"])
        if name not in lanes:
            lanes[name] = len(lanes) + 1
        events.append(
            {
                "name": name,
                "ph": "X",
                "ts": int(ev["t"]) * 1000,
                "dur": 800,
                "pid": 1,
                "tid": lanes[name],
                "args": {"value": ev["value"]},
            }
        )
    return {"displayTimeUnit": "ms", "traceEvents": events}


def render_html(doc: dict) -> str:
    errors = validate_trace(doc)
    if errors:
        raise ValueError("；".join(errors))
    subject = doc["subject"]
    cause = doc["cause"]
    closed = "已闭合" if cause["closed"] else "未闭合"
    parts = [
        "<!DOCTYPE html>",
        "<html lang='zh-CN'><head><meta charset='utf-8'>",
        f"<title>{_e(subject['name'])}</title>",
        f"<style>{_CSS}</style></head><body>",
        "<nav>",
        "<a href='#arch'>网络架构</a>",
        "<a href='#flow'>流程图</a>",
        "<a href='#scene'>现场</a>",
        "<a href='#dfx'>DFX</a>",
        "<a href='#cause'>根因分析</a>",
        "<a href='#evidence'>证据</a>",
        "</nav>",
        f"<header><h1>{_e(subject['name'])}</h1>",
        f"<p>{_e(subject.get('note', ''))}</p>",
        "<p class='api'>观测用 PyTorch 的 register_forward_hook，不改网络代码。"
        "换一张网，只换适配器，仍然填 net-inspect-v1，本页渲染不用改。</p>",
        "</header>",
        "<section id='arch'><h2>网络架构</h2>",
        "<p>不是一条直线。前进、没过的选择、回路分三种连线。每个块标明这次有没有读到内容。</p>",
        _arch_html(doc),
        "</section>",
        "<section id='flow'><h2>流程图</h2>",
        "<ol>",
    ]
    for step in doc["flow"]:
        parts.append(f"<li><b>{_e(step['title'])}</b> {_e(step.get('detail', ''))}</li>")
    parts.append("</ol></section>")
    scene = doc["scene"]
    parts.append("<section id='scene'><h2>现场</h2>")
    parts.append(f"<p>{_e(scene.get('title', ''))}</p>")
    parts.append(f"<p>{_e(scene.get('note', ''))}</p>")
    for chart in scene["charts"]:
        parts.append(_svg_chart(chart))
    parts.append("</section>")
    dfx = doc["dfx"]
    parts.append("<section id='dfx'><h2>DFX</h2>")
    parts.append(f"<p>{_e(dfx.get('definition', ''))}</p>")
    parts.append(_dfx_table(dfx["rows"]))
    parts.append("</section>")
    parts.append("<section id='cause'><h2>根因分析</h2>")
    parts.append(f"<p class='flag'>{closed}</p>")
    parts.append(f"<h3>已看到的</h3><p>{_e(cause['observed'])}</p>")
    parts.append(f"<h3>直接链</h3><p>{_e(cause['mechanism'])}</p>")
    parts.append(f"<h3>还没钉住</h3><p>{_e(cause['open'])}</p>")
    parts.append("</section>")
    parts.append("<section id='evidence'><h2>证据</h2><ul>")
    for item in doc["evidence"]:
        parts.append(f"<li>{_e(item['text'])}</li>")
    parts.append("</ul></section></body></html>")
    return "\n".join(parts)


def _arch_html(doc: dict) -> str:
    nodes = doc["architecture"]["nodes"]
    edges = doc["architecture"]["edges"]
    lanes: list[str] = []
    for node in nodes:
        lane = node.get("lane") or "节点"
        if lane not in lanes:
            lanes.append(lane)
    bits = ["<div class='lanes'>"]
    for lane in lanes:
        bits.append(f"<section class='lane'><h3>{_e(lane)}</h3>")
        for node in nodes:
            if (node.get("lane") or "节点") != lane:
                continue
            badge = ""
            if node.get("observed") is True:
                badge = "<em class='ok'>这次读到了</em>"
            elif node.get("observed") is False:
                badge = "<em class='no'>这次没读到</em>"
            bits.append(
                "<div class='node'>"
                f"<b>{_e(node['id'])}</b> {_e(node['title'])}{badge}"
                f"<small>{_e(node.get('detail', ''))}</small>"
                f"<small>{_e(node.get('reading', ''))}</small></div>"
            )
        bits.append("</section>")
    bits.append("</div><h3>连线</h3><ul class='edges'>")
    kind_name = {"loop": "回路", "reject": "选择没过", "flow": "前进"}
    for edge in edges:
        kind = edge.get("kind") or "flow"
        bits.append(
            f"<li class='k-{_e(kind)}'>{kind_name.get(kind, kind)} "
            f"{_e(edge['src'])} → {_e(edge['dst'])} {_e(edge.get('label', ''))}</li>"
        )
    bits.append("</ul>")
    taken = doc["architecture"].get("taken")
    if taken:
        bits.append(f"<p><b>这一次走的分支：</b>{_e(taken)}</p>")
    bits.append("<details><summary>同一张图的 Mermaid 文本，给外部查看器用</summary>")
    bits.append(f"<pre>{_e(mermaid_flowchart(doc))}</pre></details>")
    return "".join(bits)


def _dfx_table(rows: list[dict]) -> str:
    rich = any("block" in row for row in rows)
    if not rich:
        body = ["<table><tr><th>名字</th><th>值</th></tr>"]
        for row in rows:
            body.append(f"<tr><td>{_e(row['name'])}</td><td>{_e(str(row['value']))}</td></tr>")
        body.append("</table>")
        return "".join(body)
    body = [
        "<table><tr><th>架构块</th><th>流程</th><th>逻辑量</th><th>物理数据</th><th>这次的值</th><th>和错题的关系</th></tr>"
    ]
    for row in rows:
        if "block" not in row:
            body.append(
                f"<tr><td></td><td></td><td>{_e(row['name'])}</td><td></td>"
                f"<td>{_e(str(row['value']))}</td><td></td></tr>"
            )
            continue
        body.append(
            "<tr>"
            f"<td>{_e(row.get('block', ''))}</td>"
            f"<td>{_e(row.get('flow', ''))}</td>"
            f"<td>{_e(row.get('logic', ''))}</td>"
            f"<td>{_e(row.get('physical', ''))}</td>"
            f"<td>{_e(str(row.get('value', '')))}</td>"
            f"<td>{_e(row.get('problem', ''))}</td>"
            "</tr>"
        )
    body.append("</table>")
    return "".join(body)


def _svg_chart(chart: dict) -> str:
    values = [float(v) for v in chart["values"]]
    labels = chart.get("labels") or [str(i) for i in range(len(values))]
    marks = {int(m["index"]): m.get("role", "") for m in chart.get("marks") or []}
    n = len(values)
    width, height = 760, 200
    left, right, top, bottom = 40, 10, 12, 32
    plot_w = width - left - right
    plot_h = height - top - bottom
    vmin = min(0.0, min(values))
    vmax = max(0.0, max(values))
    if vmax == vmin:
        vmax = vmin + 1.0

    def y_of(value: float) -> float:
        return top + (vmax - value) / (vmax - vmin) * plot_h

    zero = y_of(0.0)
    gap = plot_w / max(n, 1)
    bar = gap * 0.72
    shapes = [
        f'<line x1="{left}" y1="{zero:.1f}" x2="{width - right}" y2="{zero:.1f}" stroke="#222"/>'
    ]
    colors = {"correct": "#c0392b", "answer": "#2980b9"}
    for i, value in enumerate(values):
        x = left + i * gap + (gap - bar) / 2
        y0 = y_of(value)
        top_y = min(y0, zero)
        shapes.append(
            f'<rect x="{x:.1f}" y="{top_y:.1f}" width="{bar:.1f}" height="{max(abs(zero - y0), 1):.1f}" '
            f'fill="{colors.get(marks.get(i), "#d0d0d0")}"/>'
        )
        if n <= 24:
            shapes.append(
                f'<text x="{x + bar / 2:.1f}" y="{height - 8}" text-anchor="middle" font-size="10">'
                f"{_e(str(labels[i]))}</text>"
            )
    title = _e(chart.get("title", ""))
    unit = _e(chart.get("unit", ""))
    body = "".join(shapes)
    return (
        f"<figure><figcaption>{title}（{unit}）红=要看的类，蓝=实际答出的类</figcaption>"
        f'<svg viewBox="0 0 {width} {height}" width="100%">{body}</svg></figure>'
    )


def _e(text: str) -> str:
    return html.escape(str(text), quote=True)


_CSS = """
body { margin: 0 auto; max-width: 920px; padding: 1.2rem 1.4rem 3rem;
  font: 16px/1.55 "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", sans-serif;
  color: #1a1a1a; background: #fff; }
nav { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem; }
nav a { color: #1a365d; }
h1 { font-size: 1.4rem; margin: 0 0 0.3rem; }
h2 { margin-top: 2rem; border-top: 1px solid #ddd; padding-top: 0.8rem; }
.api, .flag { background: #f4f1ea; padding: 0.6rem 0.8rem; }
.lanes { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; }
.lane { border: 1px solid #ccc; border-radius: 6px; padding: 0.4rem 0.6rem; }
.lane h3 { margin: 0.2rem 0 0.4rem; font-size: 1rem; }
.ok { color: #0b6b2a; font-style: normal; margin-left: 0.4rem; }
.no { color: #8a3b12; font-style: normal; margin-left: 0.4rem; }
.k-loop { color: #1a365d; }
.k-reject { color: #8a1f1f; }
.node { border: 1px solid #ddd; border-radius: 6px; padding: 0.35rem 0.55rem; margin: 0.3rem 0; }
.node small { display: block; color: #444; }
pre { white-space: pre-wrap; background: #f6f6f6; padding: 0.8rem; }
table { border-collapse: collapse; width: 100%; }
td, th { border: 1px solid #ddd; padding: 0.3rem 0.5rem; text-align: left; vertical-align: top; }
figure { margin: 1rem 0; }
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="把 net-inspect-v1 的 JSON 渲染成一页")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    doc = json.loads(args.trace.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_html(doc), encoding="utf-8")
    timeline = args.out.with_suffix(".timeline.json")
    timeline.write_text(
        json.dumps(to_chrome_trace(doc), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(args.out)


if __name__ == "__main__":
    main()
