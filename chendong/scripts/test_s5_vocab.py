"""s5_vocab 测试：单字建表、df、可重跑一致、超限报错。"""
from __future__ import annotations

import sys

from s5_vocab import UNK, build_vocab, VocabOverflow


def test_unk_is_row_zero() -> None:
    v = build_vocab(["水在标准大气压下的沸点是100摄氏度"])
    assert v.char_to_id[UNK] == 0


def test_single_char_unit_no_bigram() -> None:
    v = build_vocab(["ab"])
    assert "a" in v.char_to_id
    assert "b" in v.char_to_id
    assert "ab" not in v.char_to_id  # 不收二字


def test_df_counts_sentences_not_occurrences() -> None:
    v = build_vocab(["aa", "a", "b"])
    assert v.df["a"] == 2  # 两句含 a，不是 3 次出现
    assert v.df["b"] == 1


def test_idf_weight_formula() -> None:
    import math

    v = build_vocab(["a", "b", "c"])
    # df=1, n=3 -> log(1+3/1)
    assert abs(v.idf("a") - math.log(1.0 + 3 / 1)) < 1e-9
    assert v.idf(UNK) == 0.0
    assert v.idf("从未出现") == 0.0


def test_build_is_deterministic() -> None:
    sents = ["水在标准大气压下的沸点是100摄氏度", "地球绕太阳公转一周大约365天"]
    v1 = build_vocab(sents)
    v2 = build_vocab(sents)
    assert v1.char_to_id == v2.char_to_id
    assert v1.df == v2.df


def test_first_appearance_order() -> None:
    v = build_vocab(["bac", "d"])
    assert v.char_to_id["b"] == 1
    assert v.char_to_id["a"] == 2
    assert v.char_to_id["c"] == 3
    assert v.char_to_id["d"] == 4


def test_overflow_raises_not_truncates() -> None:
    huge = "".join(chr(0x4E00 + i) for i in range(600))
    try:
        build_vocab([huge])
        assert False, "应抛 VocabOverflow"
    except VocabOverflow:
        pass


def test_real_teach_facts_within_expected_range() -> None:
    v = build_vocab()  # 走真实 exam-facts-v0.jsonl 的 20 条 teach
    assert v.n_sentences == 20
    assert v.size <= 512
    # 设计预期 250-350 行（含 <unk>），只做上限断言，不锁死具体数字
    assert 1 < v.size < 512


def main() -> int:
    test_unk_is_row_zero()
    test_single_char_unit_no_bigram()
    test_df_counts_sentences_not_occurrences()
    test_idf_weight_formula()
    test_build_is_deterministic()
    test_first_appearance_order()
    test_overflow_raises_not_truncates()
    test_real_teach_facts_within_expected_range()
    print("PASS test_s5_vocab")
    return 0


if __name__ == "__main__":
    sys.exit(main())
