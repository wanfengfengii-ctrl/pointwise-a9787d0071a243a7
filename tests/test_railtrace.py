"""Standard-library unittest regression for the railtrace package.

Run from the repository root with:
    python3 -B -m unittest discover -s tests -v

The comprehensive entry point is ``verify.py``; this module keeps a fast,
dependency-free smoke/contract suite usable with plain unittest.
"""

import os
import struct
import sys
import unittest
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import railtrace as rt  # noqa: E402
from railtrace.rt01 import chunk_bytes, encode_rt01  # noqa: E402


class CountingRead:
    def __init__(self, data):
        self.data = data
        self.total = 0
        self.calls = 0

    def __call__(self, offset, n):
        self.total += n
        self.calls += 1
        return self.data[offset:offset + n]


def reference(steps, k, seed):
    x, hits = seed, 0
    for d in steps[:k]:
        z = x + d
        if z < -32768 or z > 32767:
            hits += 1
            x = -32768 if z < -32768 else 32767
        else:
            x = z
    return x, hits


class SpecExampleTests(unittest.TestCase):
    def test_example_and_k0(self):
        roll = encode_rt01([32767, 1, -1])
        sink = bytearray()
        n = rt.pack(chunk_bytes(roll, 7, empty_positions={1}), sink.extend)
        self.assertEqual(n, 3)
        reader = CountingRead(bytes(sink))
        self.assertEqual(rt.at(reader, 3, 0), (32766, 1))
        self.assertEqual(rt.at(reader, 3, -1), (32766, 0))
        self.assertEqual(rt.at(reader, 0, -1), (-1, 0))
        # Each k=3 query reads the 48B header and the 6B raw tail = 2 calls;
        # the k=0 query issues no read at all.
        self.assertEqual(reader.calls, 4)

    def test_invalid_arguments(self):
        product = rt.build_product(struct.pack("<hhh", 32767, 1, -1))
        read = CountingRead(product)
        for k, seed in [(-1, 0), (4, 0), (1.0, 0), ("1", 0), (1, 32768),
                        (1, -32769), (1, 1.0), (1, "x")]:
            with self.assertRaises(ValueError):
                rt.at(read, k, seed)


class RejectionTests(unittest.TestCase):
    def _reject(self, roll, label):
        sink = bytearray()
        calls = []

        def append(b):
            calls.append(b)
            sink.extend(b)

        result = rt.pack([roll], append)
        self.assertIsNone(result, label)
        self.assertEqual(calls, [], label)
        self.assertEqual(bytes(sink), b"", label)

    def test_rejection_matrix(self):
        steps = [1, -2, 3, 4]
        inc = struct.pack("<4h", *steps)
        good = b"RT01" + struct.pack("<I", 4) + inc
        good += struct.pack("<I", zlib.crc32(good) & 0xFFFFFFFF)
        self._reject(b"XX01" + good[4:], "bad magic")
        self._reject(encode_rt01(steps, count=0), "zero count")
        self._reject(encode_rt01(steps, count=1048577), "count too large")
        self._reject(good[:-1], "truncated crc")
        self._reject(good + b"\x00", "trailing")
        self._reject(encode_rt01(steps, corrupt_crc=True), "bad crc")
        self._reject(b"", "empty stream")

    def test_continuation_on_same_outlet(self):
        sink = bytearray()
        products = []

        def append(b):
            products.append(b)
            sink.extend(b)

        self.assertIsNone(rt.pack([encode_rt01([1], corrupt_crc=True)],
                                  append))
        self.assertEqual(len(sink), 0)
        good = encode_rt01([32767, 1, -1])
        self.assertEqual(rt.pack(chunk_bytes(good, 5), append), 3)
        self.assertEqual(len(products), 1)
        reader = CountingRead(bytes(sink))
        self.assertEqual(rt.at(reader, 3, 0), (32766, 1))
        self.assertLessEqual(reader.total, rt.COLD_READ_BUDGET)


class DifferentialAndBudgetTests(unittest.TestCase):
    def test_random_rolls(self):
        import random
        rnd = random.Random(5)
        for _ in range(15):
            n = rnd.choice([1, 255, 256, 257, 4096, 16384, 16385, 5000])
            steps = [rnd.choice([-32768, -1, 0, 1, 32767,
                                 rnd.randint(-32768, 32767)])
                     for _ in range(n)]
            roll = encode_rt01(steps)
            sink = bytearray()
            self.assertEqual(rt.pack(chunk_bytes(roll, rnd.choice([1, 4096])),
                                     sink.extend), n)
            reader = CountingRead(bytes(sink))
            for k in {0, 1, n, rnd.randint(0, n)}:
                for seed in (-32768, -1, 0, 1, 32767):
                    reader.total = 0
                    got = rt.at(reader, k, seed)
                    self.assertEqual(got, reference(steps, k, seed),
                                     f"N={n} k={k} seed={seed}")
                    self.assertLessEqual(reader.total, rt.COLD_READ_BUDGET)

    def test_max_size_budget(self):
        n = rt.MAX_STEPS
        steps = [32767 if i % 2 == 0 else -32768 for i in range(n)]
        roll = encode_rt01(steps)
        sink = bytearray()
        self.assertEqual(rt.pack(chunk_bytes(roll, 4096), sink.extend), n)
        product = bytes(sink)
        self.assertLessEqual(len(product), 32 * 1024 * 1024)
        reader = CountingRead(product)
        for k in (0, 256, 16384, n - 1, n):
            reader.total = 0
            got = rt.at(reader, k, 0)
            self.assertEqual(got, reference(steps, k, 0))
            self.assertLessEqual(reader.total, rt.COLD_READ_BUDGET,
                                 f"k={k} read {reader.total}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
