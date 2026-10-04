"""可编程工作区（第 16 条）：接口语义与写点/读点接线。"""
from __future__ import annotations

import torch

from s5_program_workspace import ProgrammableWorkspace


def test_write_overwrites_and_read_returns_it() -> None:
    ws = ProgrammableWorkspace(n_reg=4, d=64)
    ws.write(1, torch.ones(64))
    assert torch.allclose(ws.read(1), torch.ones(64))
    assert torch.allclose(ws.read(2), torch.zeros(64))  # 没写的寄存器仍是 0
    assert ws.n_writes == 1


def test_address_wraps_modulo_n_reg() -> None:
    ws = ProgrammableWorkspace(n_reg=4, d=64)
    ws.write(5, torch.full((64,), 3.0))  # 5 % 4 == 1
    assert torch.allclose(ws.read(1), torch.full((64,), 3.0))


def test_read_mean_is_zero_before_any_write() -> None:
    ws = ProgrammableWorkspace(n_reg=4, d=64)
    assert torch.allclose(ws.read_mean(), torch.zeros(64))


def test_read_mean_averages_written_registers() -> None:
    ws = ProgrammableWorkspace(n_reg=4, d=64)
    ws.write(0, torch.zeros(64))
    ws.write(1, torch.full((64,), 2.0))
    # 未写的两个寄存器仍为 0 → 均值 = (0 + 2 + 0 + 0)/4 = 0.5
    assert torch.allclose(ws.read_mean(), torch.full((64,), 0.5))


def test_read_all_is_n_by_d_flat() -> None:
    ws = ProgrammableWorkspace(n_reg=4, d=64)
    ws.write(2, torch.arange(64).float())
    flat = ws.read_all()
    assert flat.shape == (256,)
    assert torch.allclose(flat[128:192], torch.arange(64).float())


def test_write_pads_short_vector() -> None:
    ws = ProgrammableWorkspace(n_reg=2, d=64)
    ws.write(0, torch.ones(3))
    r = ws.read(0)
    assert r.shape == (64,)
    assert float(r[:3].sum()) == 3.0 and float(r[3:].sum()) == 0.0


def test_reset_clears_registers_and_counters() -> None:
    ws = ProgrammableWorkspace(n_reg=4, d=64)
    ws.write(0, torch.ones(64))
    ws.reset()
    assert torch.allclose(ws.reg, torch.zeros(4, 64)) and ws.n_writes == 0


def main() -> int:
    test_write_overwrites_and_read_returns_it()
    test_address_wraps_modulo_n_reg()
    test_read_mean_is_zero_before_any_write()
    test_read_mean_averages_written_registers()
    test_read_all_is_n_by_d_flat()
    test_write_pads_short_vector()
    test_reset_clears_registers_and_counters()
    print("PASS test_s5_program_workspace")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
