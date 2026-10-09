import json
from pathlib import Path

from chendong_n0_board_exam_5seed_from_probes import build_fiveseed_from_probes


def test_build_fiveseed_from_probes(tmp_path: Path):
    tag = "20261009"
    ob = tmp_path
    for s, hits in ((0, 14), (1, 11)):
        slug = f"n0-answer-persistent-{tag}-seed{s}-e80-spell-hash"
        (ob / f"n0-board-exam-probe-{tag}-{slug}.json").write_text(
            json.dumps(
                {
                    "exam_exact": hits / 20,
                    "teach_exact": 0.5,
                    "exam_hits": hits,
                    "teach_hits": 10,
                    "exam_split": {"second10_rate": 0.5, "second10_hits": 5},
                }
            ),
            encoding="utf-8",
        )
    assert build_fiveseed_from_probes(tag, "hash", ob) is None
    for s in (2, 3, 4):
        slug = f"n0-answer-persistent-{tag}-seed{s}-e80-spell-hash"
        (ob / f"n0-board-exam-probe-{tag}-{slug}.json").write_text(
            json.dumps(
                {
                    "exam_exact": 0.5,
                    "teach_exact": 0.5,
                    "exam_hits": 10,
                    "teach_hits": 10,
                    "exam_split": {"second10_rate": 0.0, "second10_hits": 0},
                }
            ),
            encoding="utf-8",
        )
    payload = build_fiveseed_from_probes(tag, "hash", ob)
    assert payload["aggregated_from_per_seed_probes"] is True
    assert payload["seeds"][0]["exam_hits"] == 14
    assert payload["mean_exam_exact"] == round((14 / 20 + 11 / 20 + 0.5 * 3) / 5, 4)
