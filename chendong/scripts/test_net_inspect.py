"""透视工具：渲染层不认识某一张网；钩子能挂到任意模块上。"""
from __future__ import annotations

import torch
from torch import nn

from net_inspect import SCHEMA, Probe, attach_taps, detach_taps, render_html, validate_trace


def _toy() -> dict:
    return {
        "schema": SCHEMA,
        "subject": {"name": "玩具两层网", "note": "用来证明渲染不依赖 N0。"},
        "architecture": {
            "nodes": [
                {"id": "in", "title": "输入", "detail": "4 个数"},
                {"id": "fc", "title": "线性层", "detail": "4 到 3"},
            ],
            "edges": [{"src": "in", "dst": "fc"}],
        },
        "flow": [{"title": "前向一次", "detail": "玩具样本甲"}],
        "scene": {
            "title": "玩具样本甲",
            "note": "没有脉冲网络。",
            "charts": [
                {
                    "title": "三个输出",
                    "unit": "score",
                    "labels": ["0", "1", "2"],
                    "values": [0.2, -0.4, 0.1],
                    "marks": [{"index": 1, "role": "correct"}, {"index": 0, "role": "answer"}],
                }
            ],
        },
        "dfx": {
            "definition": "可观测",
            "rows": [{"name": "参数量", "value": 15}],
        },
        "cause": {
            "closed": False,
            "observed": "玩具输出第 1 位是负的。",
            "mechanism": "这页只展示适配器写来的句子。",
            "open": "不闭合。",
        },
        "evidence": [{"text": "数字是测试写死的，不是某次训练。"}],
        "timeline": [{"name": "out", "t": 0, "value": 0.2}],
    }


def test_renderer_accepts_a_net_that_is_not_n0() -> None:
    html = render_html(_toy())
    for title in ("网络架构", "流程图", "现场", "DFX", "根因分析", "证据"):
        assert title in html
    assert "玩具样本甲" in html
    assert "未闭合" in html
    assert "空气里音速" not in html


def test_incomplete_trace_is_rejected() -> None:
    doc = _toy()
    del doc["cause"]
    assert any("cause" in err for err in validate_trace(doc))


def test_graph_keeps_loops_and_rejected_branches() -> None:
    doc = _toy()
    doc["architecture"] = {
        "nodes": [
            {"id": "A", "title": "入口", "lane": "前"},
            {"id": "G", "title": "门", "lane": "选择", "kind": "decision", "observed": False, "reading": "没读到"},
            {"id": "B", "title": "回路点", "lane": "循环"},
        ],
        "edges": [
            {"src": "A", "dst": "G", "kind": "flow"},
            {"src": "G", "dst": "B", "label": "过", "kind": "flow"},
            {"src": "G", "dst": "A", "label": "没过", "kind": "reject"},
            {"src": "B", "dst": "A", "label": "再来", "kind": "loop"},
        ],
        "taken": "这次走了没过",
    }
    html = render_html(doc)
    assert "回路" in html
    assert "选择没过" in html
    assert "class='arrow'" not in html
    assert "这次走了没过" in html
    from pathlib import Path

    text = Path(__file__).with_name("net_inspect.py").read_text(encoding="utf-8")
    assert "s5_arch" not in text
    assert "full_arch" not in text


def test_n0_adapter_fills_the_same_schema() -> None:
    from pathlib import Path

    from net_inspect_n0 import DEFAULT_CKPT, inspect_checkpoint

    if not DEFAULT_CKPT.is_file():
        return
    doc = inspect_checkpoint(DEFAULT_CKPT, 11)
    assert validate_trace(doc) == []
    assert doc["cause"]["closed"] is False
    spikes = doc["scene"]["charts"][0]["values"]
    assert spikes[11] == 0
    assert doc["scene"]["charts"][2]["values"][11] == 0
    assert sum(doc["scene"]["charts"][2]["values"]) == 8
    assert doc["scene"]["charts"][3]["values"][11] < 0
    assert abs(doc["scene"]["charts"][3]["values"][11] - max(doc["scene"]["charts"][1]["values"])) < 1e-9
    rows = {row["name"]: row["value"] for row in doc["dfx"]["rows"]}
    assert rows["错题里正确类电流最大值小于0"] == "3/12"
    assert rows["对题里正确类电流最大值小于0"] == "0/8"
    detail = rows["电流已不小于0的错题"]
    assert "脉冲仍是 0 的 3 道（12 15 17）" in detail
    assert "10→6" in detail and "18→9" in detail
    assert "脉冲更少的 4 道" in detail
    assert doc["subject"]["name"].startswith("N0")
    html = render_html(doc)
    assert "空气里音速大约是多少" in html
    assert "未闭合" in html
    assert "回路" in html
    assert "选择没过" in html
    assert "b10.fc" in html
    assert "读到了停机原因，这次走的不是这条" in html
    iface = next(row for row in doc["dfx"]["rows"] if row["logic"] == "接口和代码")
    assert "对上" in iface["value"]
    assert "Wf" in iface["value"]
    anchor = next(row for row in doc["dfx"]["rows"] if row["logic"] == "第一阶段锚点和现在的差")
    assert "类11锚点行和 -2.347" in anchor["value"]
    assert "差 +0.636" in anchor["value"]
    assert "没有符号" in anchor["value"]
    peers = next(row for row in doc["dfx"]["rows"] if row["logic"] == "同配方另几种子的锚点")
    assert "种子0开始+0.161锚点-2.347现在-1.711" in peers["value"]
    assert "种子1开始+0.797锚点-1.769现在-0.943" in peers["value"]
    assert "种子2开始+0.126锚点-3.331现在-1.330" in peers["value"]
    assert "开始时行和都为正" in peers["value"]
    assert "锚点都为负" in peers["value"]
    assert "都还没过 0" in peers["value"]
    split = next(row for row in doc["dfx"]["rows"] if row["logic"] == "前10类和后10类的锚点")
    assert "前10类锚点为负 5/10，后10类 10/10" in split["value"]
    assert "类11变化-2.508" in split["value"]
    assert "第11类在这10类里" in split["value"]
    phase1 = next(row for row in doc["dfx"]["rows"] if row["logic"] == "没教过的 10 行梯度方向")
    assert "后10类梯度行和为正 300/300" in phase1["value"]
    assert "前10类里这句没教到的行，梯度行和为正 270/270" in phase1["value"]
    assert "类11梯度行和为正 30/30" in phase1["value"]
    assert "被教那一行的梯度行和为负 30/30" in phase1["value"]
    assert "不是训练当时落盘的那 80 步" in phase1["value"]
    phase2 = next(row for row in doc["dfx"]["rows"] if row["logic"] == "第二阶段十句在现在权重上的方向")
    assert "被教那一行的梯度行和为负 30/30" in phase2["value"]
    assert "后10类里这句没教到的行，梯度行和为正 270/270" in phase2["value"]
    assert "类11在自己那句为负 3/3" in phase2["value"]
    assert "十句加起来类11仍为负 3/3" in phase2["value"]
    assert "种子0自己那句-9.975十句合计-8.494" in phase2["value"]
    assert "不是第二阶段当时落盘的逐步梯度" in phase2["value"]
    epoch1 = next(row for row in doc["dfx"]["rows"] if row["logic"] == "第一轮里交叉熵和整理各改多少")
    assert "种子0开始+0.161结束-0.865交叉熵-1.018整理-0.008十句都往下标签1之后过0最大一句占12%" in epoch1["value"]
    assert "种子1" in epoch1["value"] and "标签6之后过0" in epoch1["value"]
    assert "种子2" in epoch1["value"] and "标签1之后过0" in epoch1["value"]
    assert "种子1开始+0.797结束-0.319交叉熵-1.112整理-0.004十句都往下标签6之后过0" in epoch1["value"]
    assert "种子2开始+0.126结束-0.987交叉熵-1.088整理-0.025十句都往下标签1之后过0" in epoch1["value"]
    assert "这一轮过 0 的 3/3" in epoch1["value"]
    eight = next(row for row in doc["dfx"]["rows"] if row["logic"] == "八轮行和和锚点的差")
    assert "种子0类11行和：-0.865，-1.508，-1.809，-1.984，-2.104，-2.193，-2.264，-2.347" in eight["value"]
    assert "种子1类11行和：-0.319，-0.981，-1.290，-1.462，-1.579，-1.656，-1.716，-1.769" in eight["value"]
    assert "种子2类11行和：-0.987，-1.689，-2.178，-2.523，-2.792，-3.011，-3.192，-3.331" in eight["value"]
    assert "逐元素差为 0 的 3/3" in eight["value"]
    assert "八轮都更低的 3/3" in eight["value"]
    phase2_replay = next(row for row in doc["dfx"]["rows"] if row["logic"] == "第二阶段行和和现在读出的差")
    assert "种子0类11行和：-2.331，-2.284，-2.219，-2.144，-2.053，-1.961，-1.840，-1.711" in phase2_replay["value"]
    assert "种子1类11行和：-1.759，-1.727，-1.674，-1.607，-1.515，-1.402，-1.225，-0.943" in phase2_replay["value"]
    assert "种子2类11行和：-3.275，-3.151，-2.992，-2.802，-2.576，-2.289，-1.911，-1.330" in phase2_replay["value"]
    assert "逐元素差为 0 的 3/3" in phase2_replay["value"]
    assert "八轮都更高的 3/3" in phase2_replay["value"]
    assert "结束时仍为负的 3/3" in phase2_replay["value"]
    assert "第一轮自己那句+0.003其余+0.013其余往上5/9" in phase2_replay["value"]
    assert "第一轮自己那句+0.008其余+0.001其余往上4/9" in phase2_replay["value"]
    assert "第一轮自己那句+0.019其余+0.038其余往上6/9" in phase2_replay["value"]
    assert "八轮自己那句+0.116其余+0.520其余往上56/72" in phase2_replay["value"]
    assert "八轮自己那句+0.180其余+0.646其余往上56/72" in phase2_replay["value"]
    assert "八轮自己那句+0.443其余+1.558其余往上66/72" in phase2_replay["value"]
    assert "每轮自己/其余：+0.003/+0.013上5，+0.007/+0.040上6，+0.009/+0.055上6，+0.011/+0.064上6，+0.018/+0.072上8，+0.017/+0.075上7，+0.024/+0.097上9，+0.026/+0.103上9" in phase2_replay["value"]
    assert "每轮自己/其余：+0.008/+0.001上4，+0.011/+0.021上6，+0.014/+0.039上6，+0.017/+0.051上6，+0.020/+0.072上8，+0.025/+0.088上8，+0.032/+0.145上9，+0.053/+0.228上9" in phase2_replay["value"]
    assert "每轮自己/其余：+0.019/+0.038上6，+0.034/+0.089上7，+0.040/+0.120上8，+0.042/+0.148上9，+0.053/+0.172上9，+0.068/+0.220上9，+0.077/+0.302上9，+0.110/+0.471上9" in phase2_replay["value"]
    assert "类11动量行和开始+0.142结束-0.323" in phase2_replay["value"]
    assert "自己那句交叉熵加弹性权重梯度-41.492交叉熵步进+0.154整理-0.037" in phase2_replay["value"]
    assert "其余交叉熵加弹性权重梯度为正72/72，其中交叉熵步进仍往上68/72" in phase2_replay["value"]
    assert "类11动量行和开始+0.106结束-1.074" in phase2_replay["value"]
    assert "自己那句交叉熵加弹性权重梯度-83.157交叉熵步进+0.193整理-0.013" in phase2_replay["value"]
    assert "其余交叉熵加弹性权重梯度为正72/72，其中交叉熵步进仍往上71/72" in phase2_replay["value"]
    assert "类11动量行和开始+0.056结束-0.380" in phase2_replay["value"]
    assert "自己那句交叉熵加弹性权重梯度-33.724交叉熵步进+0.440整理+0.003" in phase2_replay["value"]
    assert "动量翻负在第1轮标签11，+0.148→-0.226" in phase2_replay["value"]
    assert "步进前动量已为负76/80" in phase2_replay["value"]
    assert "其余句在动量已为负时梯度为正且交叉熵仍往上68" in phase2_replay["value"]
    assert "动量翻负在第1轮标签11，+0.110→-0.471" in phase2_replay["value"]
    assert "动量翻负在第1轮标签11，+0.055→-0.156" in phase2_replay["value"]
    assert "Adam按步进前的动量和这一步梯度重算第11行，最大差0.000e+00，对上80步" in phase2_replay["value"]
    assert "步进前动量未负：第1轮标签10、第1轮标签11、第2轮标签10、第2轮标签11" in phase2_replay["value"]
    assert "步进前动量未负：第1轮标签10、第1轮标签11。" in phase2_replay["value"]
    assert "动量回到非负：第1轮标签19，-0.004→+0.010" in phase2_replay["value"]
    assert "动量回到非负：没有" in phase2_replay["value"]
    assert "动量翻负各次：第1轮标签11，+0.148→-0.226；第2轮标签11，+0.029→-0.361" in phase2_replay["value"]
    assert "动量翻负各次：第1轮标签11，+0.110→-0.471" in phase2_replay["value"]
    assert "动量翻负各次：第1轮标签11，+0.055→-0.156" in phase2_replay["value"]
    assert phase2_replay["value"].count(
        "读出动量和检查点逐元素差0.000e+00，二阶矩差0.000e+00，步数重放160检查点160"
    ) == 3
    assert phase2_replay["value"].count(
        "各块动量：前端动量0.000e+00二阶矩0.000e+00，读出动量0.000e+00二阶矩0.000e+00，读出偏置动量0.000e+00二阶矩0.000e+00，命题动量0.000e+00二阶矩0.000e+00，停机动量0.000e+00二阶矩0.000e+00，停机偏置动量0.000e+00二阶矩0.000e+00"
    ) == 3
    # 快层多「缺1」：参照检查点早于 B6FastLayer 的 O6 零初值生长矩阵 G，
    # 检查点里没有这个形参；其余训练块（前端/读出/命题/外层）仍逐元素复现为 0。
    assert phase2_replay["value"].count(
        "各块权重：前端0.000e+00/5，快层0.000e+00/5缺1，读出0.000e+00/5，命题0.000e+00/4，外层0.000e+00/12"
    ) == 3
    assert phase2_replay["value"].count("复位方式整数一致6/6") == 3
    assert phase2_replay["value"].count(
        "第一阶段结束对锚点：前端0.000e+00，读出0.000e+00，读出偏置0.000e+00，命题0.000e+00，停机0.000e+00，停机偏置0.000e+00"
    ) == 3
    assert phase2_replay["value"].count("快层不在锚点里") == 3
    assert phase2_replay["value"].count(
        "重算Fisher和检查点：前端0.000e+00，读出0.000e+00，读出偏置0.000e+00，命题0.000e+00，停机0.000e+00，停机偏置0.000e+00"
    ) == 3
    assert phase2_replay["value"].count("第一阶段每轮：命题绝对差0.000e+00，惊讶0.000e+00") == 3
    assert phase2_replay["value"].count("前10题考试重放0.600检查点0.600") == 3
    assert phase2_replay["value"].count("快层变化差0.000e+00") == 3
    assert phase2_replay["value"].count("两份优化器动量差0.000e+00") == 3
    assert "诊断轨后10题0.100、回考前10题0.700" in phase2_replay["value"]
    assert "诊断轨后10题0.300、回考前10题0.400" in phase2_replay["value"]
    assert "诊断轨后10题0.100、回考前10题0.400" in phase2_replay["value"]
    assert "不是检查点里的记录" in epoch1["value"]
    assert "根因不闭合" in doc["cause"]["open"]
    assert "这条重放读到的链" in doc["cause"]["open"]
    assert "前端、快层、读出、命题、外层的浮点权重也逐元素一致" in doc["cause"]["open"]
    assert doc["cause"]["closed"] is False
    assert "Blackboard.step" in html
    assert "门槛" in html
    assert "exp_avg" in html
    assert "broadcast64" in html
    b4 = next(row for row in doc["dfx"]["rows"] if row["logic"] == "每拍注入非零维")
    assert b4["value"] != "没读到"
    link = next(row for row in doc["dfx"]["rows"] if row["logic"] == "广播点乘复核")
    assert "差 0.000" in link["value"]
    rounds = next(row for row in doc["dfx"]["rows"] if row["logic"] == "各步快层脉冲和写入")
    assert "步1" in rounds["value"]
    assert "写槽" in rounds["value"]
    quiet = next(row for row in doc["dfx"]["rows"] if row["logic"] == "快层整题为 0")
    assert "题" in quiet["value"]
    c2 = next(row for row in doc["dfx"]["rows"] if row["logic"] == "C2 有没有写进空槽")
    assert "C2写进空槽" in c2["value"]
    release = next(row for row in doc["dfx"]["rows"] if row["logic"] == "低于放开线的亮槽")
    assert "合计 0" in release["value"]
    dots = next(row for row in doc["dfx"]["rows"] if row["logic"] == "三条候选和正确类权重行的点乘")
    assert "C1" in dots["value"] and "C3" in dots["value"]
    released = next(row for row in doc["dfx"]["rows"] if row["logic"] == "低于放开线的亮槽")
    assert "合计 0" in released["value"]
    b8 = next(row for row in doc["dfx"]["rows"] if row["logic"] == "新奇门挡了谁、放了谁")
    assert b8["value"] != "没读到"
    assert "拍0" in b8["value"]
    mem = next(row for row in doc["dfx"]["rows"] if row["logic"] == "正确类膜电位对门槛")
    assert "最后一拍" in mem["value"]
    assert "过门槛 0/8" in mem["value"]
    pred_mem = next(row for row in doc["dfx"]["rows"] if row["logic"] == "答成类膜电位对门槛")
    assert "过门槛 2/8" in pred_mem["value"]
    moment = next(row for row in doc["dfx"]["rows"] if row["logic"] == "读出这一行的 Adam 动量")
    assert "优化器步数" in moment["value"]
    sign = next(row for row in doc["dfx"]["rows"] if row["logic"] == "权重行的正负")
    assert "负维" in sign["value"]
    assert "/20" in sign["value"]
    align = next(row for row in doc["dfx"]["rows"] if row["logic"] == "动量和权重的方向")
    assert "余弦" in align["value"]
    grad = next(row for row in doc["dfx"]["rows"] if row["logic"] == "正确类这一行现在的梯度")
    assert "不步进" in grad["value"]
    assert "余弦" in grad["value"]
    exam = next(row for row in doc["dfx"]["rows"] if row["logic"] == "考试句和教学句的梯度")
    assert "余弦" in exam["value"]
    assert "推回" in exam["value"]
    assert "最大差" in doc["cause"]["open"]
    buckets = next(row for row in doc["dfx"]["rows"] if row["logic"] == "另外三档错题的考试句梯度")
    assert "行和" in buckets["value"]
    assert "损失" in buckets["value"]
    assert "发脉冲" in buckets["value"]
    assert "斜率" in buckets["value"]
    assert "推回" in buckets["value"]
    assert "电流都在0下" in buckets["value"]
    assert "register_forward_hook" in html
    text = Path(__file__).with_name("net_inspect.py").read_text(encoding="utf-8")
    assert "空气里音速" not in text


def test_probe_method_restores_the_original() -> None:
    class Box:
        def step(self, _x):
            return {"blocked": ["C1"], "passed": ["C2"], "touched_slots": [3], "active_count": 1}

    box = Box()
    probe = Probe()
    probe.method(box, "step")
    assert box.step(1)["blocked"] == ["C1"]
    assert probe.records[0]["call"] == "Box.step"
    assert probe.records[0]["result"]["touched_slots"] == [3]
    probe.close()
    box.step(2)
    assert len(probe.records) == 1


def test_probe_records_a_tensor_and_restores() -> None:
    class Box:
        def forward(self, x):
            return x + 1

    box = Box()
    probe = Probe()
    probe.method(box, "forward", "toy.forward")
    out = box.forward(torch.zeros(2))
    assert float(out.sum()) == 2
    brief = probe.records[0]["result"]
    assert brief["shape"] == [2]
    assert brief["sum"] == 2
    probe.close()
    assert float(box.forward(torch.zeros(2)).sum()) == 2
    assert len(probe.records) == 1


def test_forward_hook_taps_any_linear_module() -> None:
    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    net = Tiny()
    sink: list = []
    handles = attach_taps({"readout": net.fc}, sink)
    try:
        net(torch.ones(1, 4))
    finally:
        detach_taps(handles)
    assert sink[0]["name"] == "readout"
    assert sink[0]["out_shape"] == [1, 3]
    assert len(sink[0]["values"]) == 3
