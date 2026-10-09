from chendong_n0_board_exam_hash5seed import build_fiveseed


def test_build_fiveseed_monkeypatch(monkeypatch):
    calls: list[int] = []

    def fake_build(ckpt, seed=0):
        calls.append(seed)
        rows = [{"label": i, "exact": i < 9} for i in range(20)]
        return {
            "exam_exact": 0.4 + seed * 0.1,
            "teach_exact": 0.3,
            "exam_hits": 8,
            "teach_hits": 6,
            "exam_rows": rows,
        }

    monkeypatch.setattr("chendong_n0_board_exam_hash5seed.build_payload", fake_build)
    monkeypatch.setattr("chendong_n0_board_exam_hash5seed.board_ask", type("M", (), {"_CACHE": None})())
    out = build_fiveseed("20261009", seeds=(0, 1))
    assert len(out["seeds"]) == 2
    assert out["mean_exam_exact"] == 0.45
