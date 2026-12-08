#!/usr/bin/env python3
"""railtrace verification entry point.

Runs the full regression for the RT01 -> RTP1 pack/at contract:

  * spec example ([32767, 1, -1] with seeds 0 / -1);
  * every rejection class returns None with zero appends;
  * sink continuation after rejected rolls;
  * arbitrary chunk boundaries / empty chunks / one-pass streaming;
  * differential correctness vs a direct saturating reference;
  * exhaustive all-65536-seed check on a full small block;
  * max-size roll (N = 1_048_576): product <= 32 MiB and every cold query
    requests <= 16 KiB through read (header/index/probes/tail all counted);
  * the .pointwise-runtime.json manifest shape.

Exit code is non-zero if any check fails.  Run with:  python3 -B verify.py
"""

import json
import os
import random
import struct
import sys
import time
import zlib

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import railtrace as rt  # noqa: E402
from railtrace.format import build_product  # noqa: E402
from railtrace.rt01 import chunk_bytes, encode_rt01  # noqa: E402

I16_MIN = -32768
I16_MAX = 32767
BUDGET = rt.COLD_READ_BUDGET

_failures = []
_passed = 0
_test_count = 0


def test(name):
    def deco(fn):
        global _test_count
        _test_count += 1

        def runner():
            t0 = time.time()
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - report and keep running
                _failures.append((name, exc))
                print(f"FAIL  {name}  ({time.time() - t0:.2f}s)")
                import traceback
                traceback.print_exc()
            else:
                global _passed
                _passed += 1
                print(f"PASS  {name}  ({time.time() - t0:.2f}s)")
        runner.__name__ = fn.__name__
        return runner
    return deco


def assert_eq(actual, expected, msg=""):
    if actual != expected:
        raise AssertionError(f"{msg}: expected {expected!r}, got {actual!r}")


def assert_true(cond, msg):
    if not cond:
        raise AssertionError(msg)


class CountingRead:
    """Meter for the exact byte total requested through read(offset, n)."""

    def __init__(self, data):
        self.data = data
        self.nbytes = 0
        self.ncalls = 0

    def __call__(self, offset, n):
        self.nbytes += n
        self.ncalls += 1
        chunk = self.data[offset:offset + n]
        if len(chunk) != n:
            raise AssertionError(
                f"read({offset},{n}) returned {len(chunk)} bytes"
            )
        return chunk

    def reset(self):
        self.nbytes = 0
        self.ncalls = 0


def direct_reference(steps, k, seed):
    """Plain per-step saturating simulation of the first k increments."""
    x = seed
    contacts = 0
    for d in steps[:k]:
        reached = x + d
        if reached < I16_MIN or reached > I16_MAX:
            contacts += 1  # strictly out of range before clamping
            x = I16_MIN if reached < I16_MIN else I16_MAX
        else:
            x = reached
    return x, contacts


def make_raw_roll(*, magic=b"RT01", n_decl=None, increments=b"",
                  crc=None, extra=b"", truncate=None):
    if n_decl is None:
        n_decl = len(increments) // 2
    body = magic + struct.pack("<I", n_decl & 0xFFFFFFFF) + increments
    if crc is None:
        crc = zlib.crc32(body) & 0xFFFFFFFF
    roll = body + struct.pack("<I", crc & 0xFFFFFFFF) + extra
    if truncate is not None:
        roll = roll[:truncate]
    return roll


def pack_with_sink(chunks):
    sink = bytearray()
    appends = []

    def append(product):
        appends.append(product)
        sink.extend(product)

    result = rt.pack(chunks, append)
    return result, bytes(sink), appends


# ---------------------------------------------------------------------------
# 1. The worked example from the task statement.
# ---------------------------------------------------------------------------
@test("spec example [32767,1,-1] seeds 0/-1 and k=0 contract")
def t_spec_example():
    steps = [32767, 1, -1]
    roll = encode_rt01(steps)
    chunks = chunk_bytes(roll, 7, empty_positions={1, 4})
    result, product, appends = pack_with_sink(chunks)
    assert_eq(result, 3, "pack return")
    assert_eq(len(appends), 1, "exactly one append")
    assert_eq(appends[0], product, "append receives the full product")
    assert_true(product[:4] == rt.PRODUCT_MAGIC, "product magic")

    reader = CountingRead(product)
    assert_eq(rt.at(reader, 3, 0), (32766, 1), "seed 0 final")
    assert_eq(rt.at(reader, 3, -1), (32766, 0), "seed -1 final")

    zero_reader = CountingRead(product)
    assert_eq(rt.at(zero_reader, 0, 0), (0, 0), "k=0 seed 0")
    assert_eq(rt.at(zero_reader, 0, 32767), (32767, 0), "k=0 high edge seed")
    assert_eq(rt.at(zero_reader, 0, -32768), (-32768, 0),
              "k=0 low edge seed")
    assert_eq(zero_reader.ncalls, 0, "k=0 must issue no read calls")

    for bad_k, bad_seed in [(-1, 0), (4, 0), (10**9, 0), (1.0, 0),
                            ("3", 0), (None, 0)]:
        try:
            rt.at(reader, bad_k, bad_seed)
        except ValueError:
            pass
        else:
            raise AssertionError(f"k={bad_k!r} did not raise ValueError")
    for bad_seed in [32768, -32769, 1.0, "x", None]:
        try:
            rt.at(reader, 0, bad_seed)
        except ValueError:
            pass
        else:
            raise AssertionError(f"seed={bad_seed!r} did not raise ValueError")


# ---------------------------------------------------------------------------
# 2. Every rejection class -> None, zero appends.
# ---------------------------------------------------------------------------
@test("all RT01 rejection classes return None with zero appends")
def t_rejections():
    good_steps = [1, -2, 3, -4, 32767, -32768, 0]
    good_inc = struct.pack("<" + "h" * len(good_steps), *good_steps)
    good_roll = make_raw_roll(increments=good_inc)
    n_good = len(good_steps)
    full_len = 8 + 2 * n_good + 4

    bad_rolls = {
        "bad magic": make_raw_roll(magic=b"XX01", increments=good_inc),
        "count zero": make_raw_roll(n_decl=0, increments=b""),
        "count 1048577": make_raw_roll(n_decl=rt.MAX_STEPS + 1, increments=b""),
        "count u32 max": make_raw_roll(n_decl=0xFFFFFFFF, increments=b""),
        "empty chunks only": b"",
        "truncated at 0": good_roll[:0],
        "truncated at 3": good_roll[:3],
        "truncated at header": good_roll[:8],
        "truncated mid steps": good_roll[:8 + 2 * 3],
        "truncated before crc": good_roll[:full_len - 1],
        "truncated crc partial": good_roll[:full_len - 2],
        "trailing one byte": good_roll + b"\x00",
        "trailing block": good_roll + b"RT01" + b"\x00" * 16,
        "bad crc (data flipped)": good_roll[:12] + bytes(
            [good_roll[12] ^ 0xFF]) + good_roll[13:],
        "bad crc (crc flipped)": good_roll[:-1] + bytes(
            [good_roll[-1] ^ 0xFF]),
        "crc field wrong": make_raw_roll(increments=good_inc, crc=0xDEADBEEF),
    }

    for label, roll in bad_rolls.items():
        one_byte = chunk_bytes(roll, 1) if roll else [b"", b""]
        chunked = chunk_bytes(roll, 4096, empty_positions={0}) if roll else [b"", b""]
        for mode, chunks in [
            ("whole", [roll]),
            ("1-byte chunks", one_byte),
            ("chunked+empty", chunked),
            ("generator", (c for c in [roll])),
        ]:
            result, sink, appends = pack_with_sink(chunks)
            assert_eq(result, None, f"[{label}/{mode}] pack result")
            assert_eq(appends, [], f"[{label}/{mode}] no append calls")
            assert_eq(sink, b"", f"[{label}/{mode}] outlet stays empty")


# ---------------------------------------------------------------------------
# 3. The original outlet keeps receiving good rolls after rejections.
# ---------------------------------------------------------------------------
@test("outlet continuation: rejections append nothing, good rolls follow")
def t_continuation():
    sink = bytearray()
    products = []

    def append(product):
        products.append(product)
        sink.extend(product)

    bad = encode_rt01([1, 2, 3], corrupt_crc=True)
    assert_eq(rt.pack([bad], append), None, "bad roll rejected")
    assert_eq(len(products), 0, "no product after rejection")
    assert_eq(len(sink), 0, "sink still empty")

    roll1 = encode_rt01([32767, 1, -1])
    chunks1 = chunk_bytes(roll1, 5, empty_positions={0})
    n1 = rt.pack(chunks1, append)
    assert_eq(n1, 3, "first good roll step count")
    assert_eq(len(products), 1, "one append")
    product1 = bytes(sink)
    assert_eq(products[0], product1, "sink holds product1 exactly")

    roll2 = encode_rt01([-100, 200, -300, 400, -500])
    n2 = rt.pack(chunk_bytes(roll2, 13), append)
    assert_eq(n2, 5, "second good roll step count")
    assert_eq(len(products), 2, "second append on same outlet")
    product2 = bytes(sink[len(product1):])
    assert_eq(product2, products[1], "second product appended after first")
    assert_true(product2.startswith(rt.PRODUCT_MAGIC), "product2 magic")

    r1 = CountingRead(product1)
    assert_eq(rt.at(r1, 3, 0), (32766, 1), "product1 cold query")
    r2 = CountingRead(product2)
    assert_eq(rt.at(r2, 5, 0), direct_reference([-100, 200, -300, 400, -500],
                                                5, 0),
              "product2 cold query matches reference")


# ---------------------------------------------------------------------------
# 4. Chunk-boundary and determinism checks.
# ---------------------------------------------------------------------------
@test("arbitrary chunk boundaries yield identical deterministic products")
def t_chunking_and_determinism():
    rnd = random.Random(2024)
    steps = [rnd.randint(-32768, 32767) for _ in range(5000)]
    roll = encode_rt01(steps)
    _, whole_product, _ = pack_with_sink([roll])

    for chunk_size in [1, 2, 3, 7, 64, 4095, 4096, 4097]:
        chunks = chunk_bytes(roll, chunk_size)
        # Sprinkle empty chunks.
        chunks = [c for piece in chunks for c in
                  ((b"", piece) if rnd.random() < 0.05 else (piece,))]
        result, product, appends = pack_with_sink(chunks)
        assert_eq(result, len(steps), f"chunk size {chunk_size}")
        assert_eq(product, whole_product,
                  f"deterministic product at chunk size {chunk_size}")
        assert_eq(len(appends), 1, "single append")


# ---------------------------------------------------------------------------
# 5. Differential fuzz across block boundaries and seed space samples.
# ---------------------------------------------------------------------------
@test("differential fuzz vs direct simulation with 16 KiB meter")
def t_differential_fuzz():
    rnd = random.Random(424242)
    patterns = [
        lambda: rnd.randint(-32768, 32767),
        lambda: rnd.choice([-32768, -32767, -1, 0, 1, 32766, 32767]),
        lambda: rnd.randint(-5, 5),
        lambda: rnd.choice([32767, 1, -1, -32768, 1000, -1000]),
    ]
    for trial in range(40):
        n = rnd.choice([1, 2, 255, 256, 257, 511, 1000, 4096, 4097, 8192,
                        16383, 16384, 16385, rnd.randint(1, 30000)])
        gen = patterns[trial % len(patterns)]
        steps = [gen() for _ in range(n)]
        roll = encode_rt01(steps)
        result, product, _ = pack_with_sink(chunk_bytes(roll, rnd.choice(
            [1, 4, 4096])))
        assert_eq(result, n, f"trial {trial} pack N={n}")

        reader = CountingRead(product)
        k_values = {0, 1, n, rnd.randint(0, n), rnd.randint(0, n)}
        for boundary in (rt.SMALL_BLOCK, rt.SMALL_BLOCK + 1,
                        rt.BIG_BLOCK, rt.BIG_BLOCK + 1):
            if boundary <= n:
                k_values.add(boundary)
        seeds = {I16_MIN, -1, 0, 1, I16_MAX,
                rnd.randint(I16_MIN, I16_MAX),
                rnd.randint(I16_MIN, I16_MAX)}
        for k in k_values:
            for seed in seeds:
                reader.reset()
                got = rt.at(reader, k, seed)
                expected = direct_reference(steps, k, seed)
                assert_eq(got, expected,
                          f"trial {trial} N={n} k={k} seed={seed}")
                assert_true(reader.nbytes <= BUDGET,
                            f"budget trial {trial} k={k}: "
                            f"{reader.nbytes} > {BUDGET}")


# ---------------------------------------------------------------------------
# 6. Exhaustive seed sweep through the real at() on a full small block.
# ---------------------------------------------------------------------------
@test("exhaustive 65536 seeds for N=256 small-block threshold path")
def t_exhaustive_small():
    rnd = random.Random(99)
    steps = [rnd.choice([-32768, -32767, -1000, -100, -1, 0, 1, 100, 1000,
                         32766, 32767, rnd.randint(I16_MIN, I16_MAX)])
             for _ in range(rt.SMALL_BLOCK)]
    roll = encode_rt01(steps)
    _, product, _ = pack_with_sink(chunk_bytes(roll, 37))
    reader = CountingRead(product)
    worst = 0
    for seed in range(I16_MIN, I16_MAX + 1):
        reader.reset()
        got = rt.at(reader, rt.SMALL_BLOCK, seed)
        expected = direct_reference(steps, rt.SMALL_BLOCK, seed)
        assert_eq(got, expected, f"exhaustive small seed={seed}")
        worst = max(worst, reader.nbytes)
    assert_true(worst <= BUDGET, f"exhaustive sweep per-query budget {worst}")
    print(f"    exhaustive small-block sweep: worst cold query {worst} B")


# ---------------------------------------------------------------------------
# 7. Broad seed coverage on big-block geometry.
# ---------------------------------------------------------------------------
@test("big-block geometry: sampled seeds plus edges, N=16384/16385")
def t_big_block_seeds():
    rnd = random.Random(777)
    for n in (rt.BIG_BLOCK, rt.BIG_BLOCK + 1):
        steps = [rnd.choice([-32768, -32767, -5000, -100, -1, 0, 1, 100,
                             5000, 32766, 32767,
                             rnd.randint(I16_MIN, I16_MAX)])
                 for _ in range(n)]
        roll = encode_rt01(steps)
        _, product, _ = pack_with_sink([roll])
        reader = CountingRead(product)
        seeds = {I16_MIN, I16_MIN + 1, -32767, -2, -1, 0, 1, 2, 32766,
                 I16_MAX - 1, I16_MAX}
        seeds.update(rnd.randint(I16_MIN, I16_MAX) for _ in range(400))
        # k=n exercises the big-block summary path; a random k exercises the
        # small-block/raw remainder path inside the big geometry.
        k_values = [n, rnd.randint(0, n)]
        for seed in seeds:
            for k in k_values:
                reader.reset()
                got = rt.at(reader, k, seed)
                expected = direct_reference(steps, k, seed)
                assert_eq(got, expected, f"big N={n} k={k} seed={seed}")
                assert_true(reader.nbytes <= BUDGET,
                            f"big budget N={n} k={k}: {reader.nbytes}")


# ---------------------------------------------------------------------------
# 8. Maximum legal roll: size, budget and end-to-end correctness.
# ---------------------------------------------------------------------------
@test("max roll N=1048576: <=32MiB, <=16KiB cold reads, reference match")
def t_max_scale():
    n = rt.MAX_STEPS
    rnd = random.Random(20261208)
    patterns = {
        "uniform": [rnd.randint(I16_MIN, I16_MAX) for _ in range(n)],
        "alternating": [32767 if i % 2 == 0 else -32768 for i in range(n)],
    }
    strategic_k = [0, 1, 255, 256, 257, 16383, 16384, 16385, 65536,
                   n - 256, n - 1, n]
    worst_overall = 0
    for name, steps in patterns.items():
        roll = encode_rt01(steps)
        t0 = time.time()
        result, product, appends = pack_with_sink(
            rt.chunk_bytes(roll, 4096))
        pack_dt = time.time() - t0
        assert_eq(result, n, f"{name} pack N")
        assert_eq(len(appends), 1, f"{name} single append")
        assert_true(len(product) <= 32 * 1024 * 1024,
                    f"{name} product {len(product)} <= 32 MiB")
        print(f"    [{name}] pack {pack_dt:.2f}s, product "
              f"{len(product) / 1048576:.2f} MiB")

        reader = CountingRead(product)
        ks = list(strategic_k) + [rnd.randint(0, n) for _ in range(10)]
        seeds = [I16_MIN, -1, 0, 1, I16_MAX, rnd.randint(I16_MIN, I16_MAX)]
        worst = 0
        worst_desc = ""
        for k in ks:
            for seed in seeds:
                reader.reset()
                got = rt.at(reader, k, seed)
                if reader.nbytes > worst:
                    worst = reader.nbytes
                    worst_desc = f"k={k} seed={seed} calls={reader.ncalls}"
                assert_true(reader.nbytes <= BUDGET,
                            f"{name} budget k={k} seed={seed}: "
                            f"{reader.nbytes} > {BUDGET}")
                # Exact reference checks for the expensive boundary queries.
                if k in (n, n - 1) and seed in (0, -1):
                    assert_eq(got, direct_reference(steps, k, seed),
                              f"{name} reference k={k} seed={seed}")
        k_rand = rnd.randint(1, n)
        s_rand = rnd.randint(I16_MIN, I16_MAX)
        reader.reset()
        got = rt.at(reader, k_rand, s_rand)
        assert_eq(got, direct_reference(steps, k_rand, s_rand),
                  f"{name} random reference k={k_rand} seed={s_rand}")
        assert_true(reader.nbytes <= BUDGET, f"{name} random budget")
        worst_overall = max(worst_overall, worst)
        print(f"    [{name}] worst cold query = {worst} B "
              f"({worst_desc}); budget {BUDGET} B")
    print(f"    max observed cold-read total across max rolls: "
          f"{worst_overall} B")


# ---------------------------------------------------------------------------
# 9. Public format self-description / manifest contract.
# ---------------------------------------------------------------------------
@test("RTP1 header is self-describing and internally consistent")
def t_format_header():
    steps = list(range(1000))
    product = build_product(struct.pack("<1000h", *steps))
    assert_eq(product[:4], rt.PRODUCT_MAGIC, "magic")
    assert_eq(product[4], rt.PRODUCT_VERSION, "version")
    assert_eq(product[5], rt.HEADER_SIZE, "header length")
    n = struct.unpack_from("<I", product, 8)[0]
    assert_eq(n, 1000, "header N")
    g = struct.unpack_from("<H", product, 12)[0]
    s = struct.unpack_from("<H", product, 14)[0]
    assert_eq((g, s), (rt.BIG_BLOCK, rt.SMALL_BLOCK), "geometry")
    raw_off = struct.unpack_from("<I", product, 16)[0]
    raw_len = struct.unpack_from("<I", product, 20)[0]
    assert_eq((raw_off, raw_len), (rt.HEADER_SIZE, 2000), "raw region")
    si_off, si_cnt = struct.unpack_from("<II", product, 24)
    bi_off, bi_cnt = struct.unpack_from("<II", product, 32)
    st_off = struct.unpack_from("<I", product, 40)[0]
    bt_off = struct.unpack_from("<I", product, 44)[0]
    assert_eq(si_cnt, 3, "small block count 1000//256")
    assert_eq(bi_cnt, 0, "big block count 1000//16384")
    assert_true(si_off + rt.ENTRY_SIZE * si_cnt == bi_off, "index layout")
    assert_true(bi_off + rt.ENTRY_SIZE * bi_cnt == st_off, "thr layout")
    assert_true(bt_off >= st_off, "big thr offset present")
    assert_true(len(product) == bt_off, "no big region when no big blocks")


@test(".pointwise-runtime.json manifest shape and real entry files")
def t_manifest():
    path = os.path.join(ROOT, ".pointwise-runtime.json")
    with open(path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    assert_eq(manifest.get("version"), 1, "manifest version")
    assert_eq(manifest.get("kind"), "cli", "manifest kind")
    for key in ("setup", "verify", "demo"):
        argv = manifest.get(key)
        assert_true(isinstance(argv, list) and len(argv) >= 1,
                    f"{key} is an argv array")
        assert_true(all(isinstance(x, str) and x for x in argv),
                    f"{key} argv strings")
    verify_argv = manifest["verify"]
    demo_argv = manifest["demo"]
    # The script elements (after the interpreter) must exist in the repo.
    for argv in (verify_argv, demo_argv):
        script = argv[-1] if argv[0].endswith("python3") else None
        if script and script.endswith(".py"):
            assert_true(os.path.isfile(os.path.join(ROOT, script)),
                        f"manifest entry script exists: {script}")
    assert_true(os.path.isfile(os.path.join(ROOT, "demo.py")), "demo.py")
    assert_true(os.path.isfile(os.path.join(ROOT, "verify.py")), "verify.py")


def main():
    print(f"railtrace verify — python {sys.version.split()[0]} from {ROOT}")
    # The @test decorator replaces each t_* function with its runner.
    runners = [(name, obj) for name, obj in list(globals().items())
               if name.startswith("t_") and callable(obj)]
    for name, runner in runners:
        runner()
    print()
    if _failures:
        print(f"VERIFY FAILED: {len(_failures)} test group(s) failed, "
              f"{_passed}/{_test_count} groups passed")
        for name, exc in _failures:
            print(f"  - {name}: {type(exc).__name__}: {exc}")
        return 1
    print(f"VERIFY OK: {_passed}/{_test_count} test groups passed; "
          f"all assertions succeeded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
