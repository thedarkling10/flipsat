"""Random bit-flips in stored weights.

Bit numbering: position 0 is the least significant bit of a stored value.
All weight tensors of the model are seen as one long row of bits ("global bit
index"), tensor after tensor, value after value.
"""
import numpy as np

UNSIGNED_TYPE = {8: np.uint8, 16: np.uint16, 32: np.uint32}


def bits_per_value(arr: np.ndarray) -> int:
    return arr.dtype.itemsize * 8


def flip_bits(arr: np.ndarray, bit_indices) -> np.ndarray:
    out = arr.copy()
    n = bits_per_value(out)
    raw = out.reshape(-1).view(UNSIGNED_TYPE[n])
    for b in bit_indices:
        value_index, position = int(b) // n, int(b) % n
        raw[value_index] ^= raw.dtype.type(1 << position)
    return out


class BitSpace:
    def __init__(self, arrays):
        sizes = {bits_per_value(a) for a in arrays}
        if len(sizes) != 1:
            raise ValueError("all arrays must use the same number of bits per value")
        self.nbits = sizes.pop()
        self.tensor_bits = [a.size * self.nbits for a in arrays]
        self.total_bits = sum(self.tensor_bits)
        self.total_values = self.total_bits // self.nbits

    def split(self, global_bits) -> dict:
        result = {}
        for g in global_bits:
            g = int(g)
            if not 0 <= g < self.total_bits:
                raise IndexError("bit index out of range")
            tensor, start = 0, 0
            while g >= start + self.tensor_bits[tensor]:
                start += self.tensor_bits[tensor]
                tensor += 1
            result.setdefault(tensor, []).append(g - start)
        return result


def apply_flips(arrays, space: BitSpace, global_bits):
    result = list(arrays)
    for tensor, local_bits in space.split(global_bits).items():
        result[tensor] = flip_bits(arrays[tensor], local_bits)
    return result


def sample_bits(total_bits: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if k < 0 or k > total_bits:
        raise ValueError("k out of range")
    chosen = np.unique(rng.integers(0, total_bits, size=k))
    while chosen.size < k:
        extra = rng.integers(0, total_bits, size=k - chosen.size)
        chosen = np.unique(np.concatenate([chosen, extra]))
    return chosen


def sample_bits_at_position(space: BitSpace, position: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if not 0 <= position < space.nbits:
        raise ValueError("bit position out of range")
    values = sample_bits(space.total_values, k, rng)
    return values * space.nbits + position


def sample_ber(space: BitSpace, ber: float, rng: np.random.Generator) -> np.ndarray:
    k = int(rng.binomial(space.total_bits, ber))
    return sample_bits(space.total_bits, k, rng)
