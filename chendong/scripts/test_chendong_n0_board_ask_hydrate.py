from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from chendong_n0_board_ask import _load_ckpt_blob, _resolve_body_ckpt


def test_resolve_body_ckpt_strips_repo_prefix(tmp_path: Path, monkeypatch):
    body = tmp_path / "body"
    body.mkdir(parents=True)
    pt = body / "fake-only-in-tmp-20261009-seed0-e80-spell-hash.pt"
    pt.write_bytes(b"x")
    monkeypatch.setattr("_paths.DATA", tmp_path)
    long = f"chendong/data/body/{pt.name}"
    path, name = _resolve_body_ckpt(long)
    assert path == pt.resolve()
    assert name == pt.name


def test_load_ckpt_blob_hydrates_phase1_bundle(tmp_path: Path):
    p = tmp_path / "phase1.pt"
    torch.save({"phase_done": 1, "seed": 0, "front": "hash"}, p)
    fake_inf = {"stage1": {}, "front": "hash", "answer_head": {}, "symbols": ["0"]}
    rows = [{"teach": "t", "exam": "e", "answer": "1", "label": 0}] * 20
    with patch("chendong_exam_facts._facts", return_value=rows), patch(
        "s5_vocab.build_vocab", return_value=MagicMock()
    ), patch(
        "chendong_n0_full_arch_train.continue_answer_phase2",
        return_value={"inference_blob": fake_inf},
    ) as m:
        b1 = _load_ckpt_blob(p)
        b2 = _load_ckpt_blob(p)
    assert m.call_count == 1
    assert b1 is b2
    assert b1["front"] == "hash"
