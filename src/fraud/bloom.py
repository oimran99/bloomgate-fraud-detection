"""Counting Bloom filter (Fan et al., 2000) used as the fraud "memory" in the streaming triage.

* m counters (uint8) and k hash functions, sized from capacity n and target false-positive rate p:
      m = -n ln p / (ln 2)^2,   k = (m / n) ln 2
* k indices per key via Kirsch-Mitzenmacher double hashing on one 128-bit BLAKE2b digest.
* add / remove (counters make deletion possible, e.g. when an allow-list key is revoked)
* counter threshold: `bits(min_count=t)` lets a key block only after t independent flags
* `bits()` exports a packed bitmap (m/8 bytes) that is broadcast to Spark executors, so membership
  tests run in parallel next to the data while the driver keeps the single authoritative copy.
"""
import hashlib
import math

import numpy as np


def _hash_pair(key: str) -> tuple[int, int]:
    d = hashlib.blake2b(key.encode(), digest_size=16).digest()
    return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little") | 1


def indices(key: str, m: int, k: int) -> np.ndarray:
    h1, h2 = _hash_pair(key)
    return (h1 + np.arange(k, dtype=object) * h2) % m


class CountingBloomFilter:
    def __init__(self, capacity: int = 100_000, fp_rate: float = 1e-3):
        self.capacity = capacity
        self.fp_rate = fp_rate
        self.m = int(math.ceil(-capacity * math.log(fp_rate) / math.log(2) ** 2))
        self.k = max(1, int(round(self.m / capacity * math.log(2))))
        self.counters = np.zeros(self.m, dtype=np.uint8)
        self.n_items = 0

    # -- core ops ---------------------------------------------------------------
    def _idx(self, key):
        return np.fromiter((int(i) for i in indices(key, self.m, self.k)), dtype=np.int64, count=self.k)

    def add(self, key: str):
        idx = self._idx(key)
        self.counters[idx] = np.minimum(self.counters[idx].astype(np.int16) + 1, 255).astype(np.uint8)
        self.n_items += 1

    def remove(self, key: str):
        idx = self._idx(key)
        if np.all(self.counters[idx] > 0):
            self.counters[idx] -= 1
            self.n_items -= 1

    def __contains__(self, key: str) -> bool:
        return bool(np.all(self.counters[self._idx(key)] > 0))

    def contains_many(self, keys) -> np.ndarray:
        return np.fromiter((k in self for k in keys), dtype=bool)

    # -- distribution -----------------------------------------------------------
    def bits(self, min_count: int = 1) -> bytes:
        """Packed bitmap of counters >= min_count. With min_count = t a key tests positive only once it was
        added about t times (count-min estimate, never an underestimate), so a single model mistake does not block."""
        return np.packbits(self.counters >= min_count).tobytes()

    # -- diagnostics ------------------------------------------------------------
    def fill_ratio(self) -> float:
        return float((self.counters > 0).mean())

    def expected_fpr(self) -> float:
        return float((1 - math.exp(-self.k * self.n_items / self.m)) ** self.k)

    def memory_bytes(self) -> int:
        return int(self.counters.nbytes)


def make_bitmap_checker(bits: bytes, m: int, k: int):
    """Executor-side read-only membership test against a broadcast bitmap."""
    bitmap = np.unpackbits(np.frombuffer(bits, dtype=np.uint8))[:m].astype(bool)

    def contains(key: str) -> bool:
        if key is None:
            return False
        return all(bitmap[int(i)] for i in indices(key, m, k))

    return contains
