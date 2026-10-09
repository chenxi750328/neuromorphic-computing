from __future__ import annotations

import chendong_l0_l1_probe as mod


def test_sigma_positive():
    t = mod.torch.tensor([0.5])
    assert float(mod._sigma(t)) > 0


def test_arm_structure(monkeypatch):
    device = mod.torch.device("cpu")
    rows = [
        {"label": i, "teach": f"t{i}", "exam": f"e{i}", "answer": str(i)} for i in range(20)
    ]

    monkeypatch.setattr(mod, "_facts", lambda: rows)

    def fake_acc(net, r, field, device):
        return 0.5

    monkeypatch.setattr(mod, "_acc", fake_acc)
    monkeypatch.setattr(mod, "_train_l0", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_train_l1", lambda *a, **k: None)
    out = mod._arm("L0", 0, rows[:10], rows[10:], device)
    assert set(out) == {"exam_first", "exam_second", "retest_first"}
