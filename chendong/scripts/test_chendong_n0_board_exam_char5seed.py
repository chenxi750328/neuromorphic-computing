from chendong_n0_board_exam_char5seed import build_fiveseed


def test_build_fiveseed_monkeypatch(monkeypatch):
    def fake_build(ckpt, seed=0):
        rows = [{"label": i, "exact": False} for i in range(20)]
        return {
            "exam_exact": 0.5,
            "teach_exact": 0.4,
            "exam_hits": 10,
            "teach_hits": 8,
            "exam_rows": rows,
        }

    monkeypatch.setattr("chendong_n0_board_exam_char5seed.build_payload", fake_build)
    out = build_fiveseed("20261009", seeds=(0,))
    assert out["mean_exam_exact"] == 0.5
