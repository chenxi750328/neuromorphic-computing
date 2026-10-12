"""G3 守口链：默认 tag 须跟证据日，禁止 date.today().strftime 作默认。"""
from pathlib import Path

# day_regress / checkpoint / board refresh 会调用的 G3 旁路与断点脚本（G4 embed 日刷除外）。
G3_CHAIN_SCRIPTS = (
    "chendong_n0_holdout_wording_compare.py",
    "chendong_n0_board_train_exam_reconcile.py",
    "chendong_n0_board_exam_compare.py",
    "chendong_n0_board_exam_5seed_from_probes.py",
    "chendong_n0_board_exam_probe.py",
    "chendong_n0_board_sheet_probe.py",
    "chendong_n0_board_exam_hash5seed.py",
    "chendong_n0_board_exam_char5seed.py",
    "chendong_n0_hash_seed0_phase2_verify.py",
    "chendong_n0_char_seed0_phase2_verify.py",
    "chendong_n0_answer_persistent_spell.py",
    "chendong_n0_hash_seed12_breakpoint_confirm.py",
    "chendong_n0_hash_seed0_breakpoint_confirm.py",
    "chendong_n0_hash_seed_group_breakpoint_confirm.py",
    "chendong_n0_char_seed0_breakpoint_confirm.py",
    "chendong_n0_char_seed_group_breakpoint_confirm.py",
    "chendong_n0_holdout_wording_probe.py",
    "chendong_n0_phase2_surprise_probe.py",
)

FORBIDDEN = "date.today().strftime"


def test_g3_chain_scripts_do_not_default_calendar_tag():
    scripts = Path(__file__).resolve().parent
    bad: list[str] = []
    for name in G3_CHAIN_SCRIPTS:
        text = (scripts / name).read_text(encoding="utf-8")
        if FORBIDDEN in text:
            bad.append(name)
    assert not bad, f"G3 守口脚本仍用日历默认 tag: {bad}"


def test_g3_board_refresh_shell_uses_evidence_tag():
    root = Path(__file__).resolve().parents[2]
    sh = root / "chendong/scripts/chendong_g3_board_refresh.sh"
    text = sh.read_text(encoding="utf-8")
    assert "chendong_g3_evidence_tag.py" in text
    assert "date +%Y%m%d" not in text
    assert "chendong_g3_hash_seed0_checkpoint.sh" in text
