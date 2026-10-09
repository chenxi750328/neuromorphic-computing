import json
from pathlib import Path

import torch

from chendong_n0_answer_persistent_spell import (
    ckpt_path,
    outbox_path,
    run_phase1,
    run_phase2,
)


def test_cross_process_phase2_does_not_touch_phase1_ckpt(tmp_path: Path):
    root = tmp_path
    tag = "20990101"
    ckpt = ckpt_path(root, tag, 0, 1, "hash")
    run_phase1(root, tag, 0, 1, "hash", "-w-ctr0.5-ctrspk-ctr2", force=True)
    bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert bundle["phase_done"] == 1
    mtime = ckpt.stat().st_mtime
    run_phase2(root, tag, 0, 1, "hash", "-w-ctr0.5-ctrspk-ctr2", force=True)
    assert ckpt.stat().st_mtime == mtime
    ob = outbox_path(root, tag, 0, 1, "hash")
    assert ob.is_file()
    blob = json.loads(ob.read_text(encoding="utf-8"))
    assert blob["knobs"]["phase1_ckpt"] == str(ckpt.relative_to(root))
    assert blob["replayed_first_ten"] is False


def test_ckpt_and_outbox_names_match_hash_seed0_convention():
    root = Path("/home/cx/neuromorphic-computing")
    assert ckpt_path(root, "20261009", 0, 80, "hash").name == (
        "n0-answer-persistent-20261009-seed0-e80-spell-hash.pt"
    )
    assert outbox_path(root, "20261009", 0, 80, "hash").name == (
        "n0-answer-persistent-20261009-seed0-e80-spell-hash.json"
    )
