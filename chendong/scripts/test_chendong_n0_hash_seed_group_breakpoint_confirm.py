from pathlib import Path

import pytest

from chendong_n0_hash_seed_group_breakpoint_confirm import build_payload


@pytest.mark.parametrize("group, seeds", [("12", (1, 2)), ("34", (3, 4))])
def test_build_payload_confirmed(tmp_path: Path, group: str, seeds: tuple[int, ...]):
    root = tmp_path
    tag = "20261009"
    body = root / "chendong/data/body"
    ob = root / "chendong/data/outbox"
    body.mkdir(parents=True)
    ob.mkdir(parents=True)
    seed_rows = []
    for seed in seeds:
        pt = body / f"n0-answer-persistent-{tag}-seed{seed}-e80-spell-hash.pt"
        pt.write_bytes(b"x")
        seed_rows.append(
            {
                "seed": seed,
                "exam_first": 0.9,
                "exam_second": 0.7,
                "retest_first": 0.5,
                "FAST-LIVE": False,
                "matches_single_process_raw": True,
                "replayed_first_ten": False,
                "ckpt": f"chendong/data/body/n0-answer-persistent-{tag}-seed{seed}-e80-spell-hash.pt",
            }
        )
    ob.joinpath(f"n0-answer-persistent-{tag}-seed{group}-e80-spell-hash.json").write_text(
        __import__("json").dumps({"seeds": seed_rows}),
        encoding="utf-8",
    )
    p = build_payload(root, tag, group)
    assert p["confirmed"] is True
    assert len(p["seeds"]) == len(seeds)
