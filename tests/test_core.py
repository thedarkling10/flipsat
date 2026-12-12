"""Unit tests for formats and bit-flips. Run: python tests/test_core.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bitflip import (BitSpace, apply_flips, flip_bits, sample_ber, sample_bits,
                         sample_bits_at_position)
from src.formats import decode, encode, range_bound, range_check


def test_roundtrip():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.1, size=(16, 3, 3, 3)).astype(np.float32)
    assert np.array_equal(decode(encode(w, "fp32")), w)
    assert np.allclose(decode(encode(w, "fp16")), w, atol=1e-3)
    s = encode(w, "int8")
    assert s.data.dtype == np.int8 and s.data.min() >= -127 and s.data.max() <= 127
    assert np.max(np.abs(decode(s) - w)) <= s.scale / 2 + 1e-7


def test_bits_per_value():
    w = np.zeros((4, 4), np.float32) + 0.5
    assert encode(w, "fp32").n_bits == 16 * 32
    assert encode(w, "fp16").n_bits == 16 * 16
    assert encode(w, "int8").n_bits == 16 * 8


def test_double_flip_restores():
    rng = np.random.default_rng(1)
    w = rng.normal(size=100).astype(np.float32)
    bits = sample_bits(w.size * 32, 20, rng)
    once = flip_bits(w, bits)
    assert not np.array_equal(once.view(np.uint32), w.view(np.uint32))
    twice = flip_bits(once, bits)
    assert np.array_equal(twice.view(np.uint32), w.view(np.uint32))


def test_flip_does_not_modify_input():
    w = np.array([0.12], np.float32)
    flip_bits(w, [30])
    assert w[0] == np.float32(0.12)


def test_slide3_examples():
    """The 'one flipped bit in one weight' examples from the pitch deck."""
    w = np.array([0.12], np.float32)
    fp32 = decode(encode(w, "fp32"), flip_bits(encode(w, "fp32").data, [30]))
    assert 4.0e37 < fp32[0] < 4.2e37

    s16 = encode(w, "fp16")
    fp16 = decode(s16, flip_bits(s16.data, [14]))
    assert 7800 < fp16[0] < 7900

    q = np.array([12], np.int8)
    flipped = flip_bits(q, [7])
    assert flipped[0] == -116
    assert np.isclose(flipped[0] * 0.01, -1.16)


def test_sign_bit_fp32():
    w = np.array([0.5, -2.0], np.float32)
    out = flip_bits(w, [31, 32 + 31])
    assert np.array_equal(out, -w)


def test_sample_bits_distinct_and_in_range():
    rng = np.random.default_rng(2)
    b = sample_bits(1000, 900, rng)
    assert b.size == 900 and np.unique(b).size == 900
    assert b.min() >= 0 and b.max() < 1000
    assert sample_bits(10, 0, rng).size == 0


def test_bitspace_locate_and_apply():
    a = np.zeros(3, np.int8)
    b = np.zeros(2, np.int8)
    sp = BitSpace([a, b])
    assert sp.total_bits == 40 and sp.total_values == 5
    out = apply_flips([a, b], sp, [0, 24 + 1, 39])
    assert out[0].tolist() == [1, 0, 0]
    assert out[1].tolist() == [2, -128]
    assert a.tolist() == [0, 0, 0]


def test_bitspace_rejects_mixed_widths():
    try:
        BitSpace([np.zeros(2, np.float32), np.zeros(2, np.int8)])
    except ValueError:
        return
    raise AssertionError("mixed widths should fail")


def test_bit_position_sampling():
    rng = np.random.default_rng(3)
    sp = BitSpace([np.zeros(50, np.float16), np.zeros(30, np.float16)])
    bits = sample_bits_at_position(sp, 14, 25, rng)
    assert np.all(bits % 16 == 14) and np.unique(bits).size == 25
    out = apply_flips([np.zeros(50, np.float16), np.zeros(30, np.float16)], sp, bits)
    changed = sum(int(np.count_nonzero(o)) for o in out)
    assert changed == 25


def test_range_check_clean_is_identity():
    rng = np.random.default_rng(5)
    w = rng.normal(0, 0.1, size=500).astype(np.float32)
    for fmt in ("fp32", "fp16", "int8"):
        s = encode(w, fmt)
        clean = decode(s)
        assert np.array_equal(range_check(clean, range_bound(s)), clean)


def test_range_check_zeroes_exploded_weights():
    w = np.array([0.12, -0.3, 0.05], np.float32)
    s = encode(w, "fp32")
    hit = decode(s, flip_bits(s.data, [30]))
    out = range_check(hit, range_bound(s))
    assert out.tolist() == [0.0, np.float32(-0.3), np.float32(0.05)]
    nan = np.array([np.nan, np.inf, 0.1], np.float32)
    assert range_check(nan, 0.2).tolist() == [0.0, 0.0, np.float32(0.1)]
    s16 = encode(w, "fp16")
    hit16 = decode(s16, flip_bits(s16.data, [14]))
    assert range_check(hit16, range_bound(s16))[0] == 0.0


def test_ber_count_scales_with_bits():
    rng = np.random.default_rng(4)
    n = 100_000
    sp32 = BitSpace([np.zeros(n, np.float32)])
    sp8 = BitSpace([np.zeros(n, np.int8)])
    k32 = np.mean([sample_ber(sp32, 1e-4, rng).size for _ in range(200)])
    k8 = np.mean([sample_ber(sp8, 1e-4, rng).size for _ in range(200)])
    assert abs(k32 - 320) < 15 and abs(k8 - 80) < 5


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"\nall {len(tests)} tests passed")
