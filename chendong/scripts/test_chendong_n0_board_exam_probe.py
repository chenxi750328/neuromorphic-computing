from __future__ import annotations

from chendong_n0_board_exam_probe import build_payload


def test_build_payload_rates(monkeypatch):
    facts = [
        {"id": "f00", "label": 0, "teach": "t0", "exam": "e0", "answer": "A"},
        {"id": "f01", "label": 1, "teach": "t1", "exam": "e1", "answer": "B"},
    ]

    def fake_ask(text, seed=0, ckpt="x.pt"):
        return {"answer": "A" if text == "e0" else "X", "stop_reason": "H2", "k_stop": 2}

    monkeypatch.setattr("chendong_n0_board_exam_probe._facts", lambda: facts)
    monkeypatch.setattr("chendong_n0_board_exam_probe.ask", fake_ask)
    p = build_payload("fake.pt")
    assert p["n_facts"] == 2
    assert p["exam_hits"] == 1
    assert p["exam_exact"] == 0.5
    assert p["exam_split"]["first10_hits"] == 1
    assert "load_meta" in p
