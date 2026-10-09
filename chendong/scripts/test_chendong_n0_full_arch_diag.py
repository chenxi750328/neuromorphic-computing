from chendong_n0_full_arch_diag import diagnose


def test_diagnose_seed0_returns_stop_reason_histogram():
    row = diagnose(0)
    assert row["seed"] == 0
    counts = row["stop_reason_counts"]
    assert set(counts) >= {"H1", "H2_prop_gate_fail", "H2_no_new_k", "H3"}
    assert sum(counts.values()) == 80
    assert row["pg2_novelty_max"] is not None
    assert row["pg2_novelty_max"] < 0.15
