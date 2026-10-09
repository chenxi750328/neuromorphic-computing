from pathlib import Path

from chendong_n0_hash_seed12_breakpoint_confirm import build_payload


def test_build_payload_confirmed(tmp_path: Path):
    root = tmp_path
    tag = "20261009"
    body = root / "chendong/data/body"
    ob = root / "chendong/data/outbox"
    body.mkdir(parents=True)
    ob.mkdir(parents=True)
    for seed in (1, 2):
        pt = body / f"n0-answer-persistent-{tag}-seed{seed}-e80-spell-hash.pt"
        pt.write_bytes(b"x")
    ob.joinpath(f"n0-answer-persistent-{tag}-seed12-e80-spell-hash.json").write_text(
        __import__("json").dumps(
            {
                "seeds": [
                    {
                        "seed": 1,
                        "exam_first": 0.9,
                        "exam_second": 0.6,
                        "retest_first": 0.5,
                        "FAST-LIVE": False,
                        "matches_single_process_raw": True,
                        "replayed_first_ten": False,
                        "ckpt": f"chendong/data/body/n0-answer-persistent-{tag}-seed1-e80-spell-hash.pt",
                    },
                    {
                        "seed": 2,
                        "exam_first": 1.0,
                        "exam_second": 0.6,
                        "retest_first": 0.6,
                        "FAST-LIVE": False,
                        "matches_single_process_raw": True,
                        "replayed_first_ten": False,
                        "ckpt": f"chendong/data/body/n0-answer-persistent-{tag}-seed2-e80-spell-hash.pt",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    p = build_payload(root, tag)
    assert p["confirmed"] is True
    assert len(p["seeds"]) == 2
