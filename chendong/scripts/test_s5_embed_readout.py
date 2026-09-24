"""EmbedLifReadout 测试：形状、<unk> 永零、旧行冻结、能训练。"""
from __future__ import annotations

import sys

import torch

from s5_embed_readout import EmbedLifReadout
from s5_vocab import build_vocab


def _small_net(n_cls: int = 4) -> EmbedLifReadout:
    torch.manual_seed(0)
    vocab = build_vocab(["甲乙丙", "丁戊己", "庚辛壬"])
    return EmbedLifReadout(vocab, d_h=8, n_cls=n_cls, t=4, beta=0.9)


def test_read_shape() -> None:
    net = _small_net(n_cls=4)
    net.write("甲乙")
    out = net.read()
    assert out.shape == (1, 4)


def test_unk_row_stays_zero_after_training() -> None:
    net = _small_net(n_cls=4)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(5):
        net.write("甲乙丙")
        y = torch.tensor([1])
        net.update(y, opt)
    assert torch.allclose(net.emb.weight[0], torch.zeros_like(net.emb.weight[0]))


def test_oov_char_uses_zero_row_no_crash() -> None:
    net = _small_net(n_cls=4)
    net.write("从未出现的字")
    out = net.read()
    assert out.shape == (1, 4)


def test_freeze_fc2_rows_blocks_gradient() -> None:
    net = _small_net(n_cls=4)
    net.freeze_fc2_rows(range(0, 2))
    before_w = net.fc2.weight.detach().clone()
    before_b = net.fc2.bias.detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=1e-1)
    for _ in range(10):
        net.write("甲乙丙")
        y = torch.tensor([3])
        net.update(y, opt)
    after_w = net.fc2.weight.detach()
    after_b = net.fc2.bias.detach()
    # 冻结的 0-1 行不变
    assert torch.allclose(before_w[0:2], after_w[0:2])
    assert torch.allclose(before_b[0:2], after_b[0:2])
    # 未冻结的 2-3 行应该变了
    assert not torch.allclose(before_w[2:4], after_w[2:4])


def test_loss_goes_down_with_training() -> None:
    net = _small_net(n_cls=4)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    rows = [("甲乙丙", 0), ("丁戊己", 1), ("庚辛壬", 2)]
    losses = []
    for _ in range(30):
        total = 0.0
        for text, label in rows:
            net.write(text)
            y = torch.tensor([label])
            total += net.update(y, opt)
        losses.append(total)
    assert losses[-1] < losses[0]


def main() -> int:
    test_read_shape()
    test_unk_row_stays_zero_after_training()
    test_oov_char_uses_zero_row_no_crash()
    test_freeze_fc2_rows_blocks_gradient()
    test_loss_goes_down_with_training()
    print("PASS test_s5_embed_readout")
    return 0


if __name__ == "__main__":
    sys.exit(main())
