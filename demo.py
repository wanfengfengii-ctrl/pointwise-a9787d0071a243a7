#!/usr/bin/env python3
"""railtrace terminal demo.

真实演示原题关键场景：
  1. 把三类拒件（坏魔数 / 错 CRC / 截断或尾随）切成 <=4096B 的片（含空片）
     送给 pack，如实打印 None 与“零追加”；
  2. 同一个出口（bytearray）随后接收好卷，pack 返步数并追加 RTP1 成品，
     即“原出口可续收好卷”；
  3. 用带字节计数的 read 对成品做冷查 at：演示 [32767,1,-1] 从 seed 0/-1
     出发末态读数汇合于 32766，但累计触轨次数分别为 1 / 0；
  4. 再用一卷 120000 步的大卷展示成品体积与每次冷查 read 合计均在限制内，
     并与直接回放参考实现比对。

任何断言失败都会以非零退出码结束。运行： python3 -B demo.py
"""

import os
import struct
import sys
import traceback
import zlib

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import railtrace as rt  # noqa: E402
from railtrace.rt01 import chunk_bytes, encode_rt01  # noqa: E402

I16_MIN, I16_MAX = -32768, 32767


class MeteredRead:
    """Wraps product bytes and sums every byte requested via read()."""

    def __init__(self, data):
        self.data = data
        self.total_bytes = 0
        self.calls = 0

    def __call__(self, offset, n):
        self.total_bytes += n
        self.calls += 1
        return self.data[offset:offset + n]


def direct_replay(steps, k, seed):
    x, hits = seed, 0
    for d in steps[:k]:
        z = x + d
        if z < I16_MIN or z > I16_MAX:
            hits += 1
            x = I16_MIN if z < I16_MIN else I16_MAX
        else:
            x = z
    return x, hits


def line(title=""):
    print()
    print("=" * 72)
    if title:
        print(title)
        print("-" * 72)


def main():
    print("railtrace 演示：纸幅张力台换表后的新起点旧卷复查")
    print(f"Python {sys.version.split()[0]}；库版本 {rt.__version__}；"
          f"冷查预算 {rt.COLD_READ_BUDGET} B，成品上限 32 MiB")

    # 共用出口：所有 pack 调用都追加到同一个 bytearray。
    outlet = bytearray()
    append_calls = []

    def append(product):
        append_calls.append(len(product))
        outlet.extend(product)

    # ------------------------------------------------------------------
    # 1) 拒件：每种都应返回 None 且对出口零追加。
    # ------------------------------------------------------------------
    line("场景 1：受控拒绝（坏魔数 / 错 CRC / 截断 / 尾随）")

    good_steps = [32767, 1, -1, 1000, -2000]
    good_roll = encode_rt01(good_steps)

    bad_magic = b"XX01" + good_roll[4:]
    bad_crc = encode_rt01(good_steps, corrupt_crc=True)
    truncated = good_roll[: len(good_roll) - 5]          # 丢掉 CRC 尾部
    trailing = good_roll + b"\x00\x00\x00\x00"          # CRC 后多 4 字节

    rejection_cases = [
        ("坏魔数 RT01->XX01", bad_magic, 11),
        ("CRC32 错误", bad_crc, 13),
        ("截断（缺尾 5 字节）", truncated, 17),
        ("CRC 后尾随 4 字节", trailing, 19),
    ]
    for label, roll, piece in rejection_cases:
        before = len(outlet)
        chunks = chunk_bytes(roll, piece, empty_positions={0, 2})
        # 校验分片确实满足 <=4096B 且混入了空片。
        assert all(len(c) <= 4096 for c in chunks), "chunk 超过 4096B"
        result = rt.pack(iter(chunks), append)
        after = len(outlet)
        print(f"  [{label}] pack -> {result!r}；"
              f"append 调用 {len(append_calls)} 次（累计长度 {append_calls}）；"
              f"出口 {before}B -> {after}B（本次追加 {after - before}B）")
        assert result is None, f"{label} 应被拒绝"
        assert after == before, f"{label} 不得向出口追加任何字节"

    print("  结论：四类拒件均实报 None，且出口保持为空、零追加。")

    # ------------------------------------------------------------------
    # 2) 同一出口续收好卷。
    # ------------------------------------------------------------------
    line("场景 2：原出口续收好卷（题面样例 [32767, 1, -1]）")
    example_steps = [32767, 1, -1]
    example_roll = encode_rt01(example_steps)
    chunks = chunk_bytes(example_roll, 7, empty_positions={1})
    print(f"  源卷 {len(example_roll)}B，切成 {len(chunks)} 片"
          f"（含空片），每片 <=4096B，单遍消费。")
    n_steps = rt.pack(chunks, append)
    product = bytes(outlet)
    print(f"  pack -> 步数 {n_steps}（期望 3）；"
          f"append 调用累计 {len(append_calls)} 次，"
          f"成品 {len(product)}B，魔数 {product[:4]!r}")
    assert n_steps == 3
    assert product[:4] == rt.PRODUCT_MAGIC
    assert len(product) == 54  # 48B 头 + 3*2B 增量；无完整块索引

    # ------------------------------------------------------------------
    # 3) 冷查：新起点回放旧卷，读数汇合但触轨次数可区分。
    # ------------------------------------------------------------------
    line("场景 3：at(read,k,seed) 冷查 —— 汇合读数 / 不同触轨次数")
    reader = MeteredRead(product)

    q0 = rt.at(reader, 0, 0)
    print(f"  at(read, 0, 0)      = {q0}  （k=0 直接返 (seed,0)，"
          f"read 调用 {reader.calls} 次、请求 {reader.total_bytes}B）")
    assert q0 == (0, 0) and reader.calls == 0

    reader = MeteredRead(product)
    q_seed0 = rt.at(reader, 3, 0)
    bytes_seed0 = reader.total_bytes
    q_seed_m1 = rt.at(reader, 3, -1)
    bytes_seed_m1 = reader.total_bytes - bytes_seed0
    print(f"  at(read, 3,  0)      = {q_seed0}  （本次 read 合计 "
          f"{bytes_seed0}B）")
    print(f"  at(read, 3, -1)      = {q_seed_m1}  （本次 read 合计 "
          f"{bytes_seed_m1}B）")
    print("  说明：两步末读数都汇合到 32766；但 seed=0 时第 2 步 "
          "32767+1=32768 严格越上界、夹紧并计 1 次触轨；seed=-1 全程不越界，"
          "触轨 0 次。换表后的新起点必须保留这一区分。")
    assert q_seed0 == (32766, 1)
    assert q_seed_m1 == (32766, 0)

    # 非法参数受控报错。
    for bad_k, bad_seed in [(4, 0), (-1, 0), (1, 32768), (1, -32769),
                            (1.5, 0), (1, "x")]:
        try:
            rt.at(MeteredRead(product), bad_k, bad_seed)
        except ValueError as exc:
            print(f"  非法入参 at(read, {bad_k!r}, {bad_seed!r}) "
                  f"-> ValueError: {exc}")
        else:
            raise AssertionError(f"非法入参未报错: {(bad_k, bad_seed)}")

    # ------------------------------------------------------------------
    # 4) 大卷规模与 16 KiB 冷查预算实证。
    # ------------------------------------------------------------------
    line("场景 4：120000 步大卷 —— 成品体积与冷查 read 预算")
    n_big = 120_000
    # 确定性的“顶轨-回程”波形，制造大量夹紧/触轨与阈值分类。
    wave = ([32767, 1, -1, -100, 50, -32768, 1, 1] * 15000)
    big_steps = wave[:n_big]
    big_roll = encode_rt01(big_steps)
    big_outlet = bytearray()
    big_n = rt.pack(chunk_bytes(big_roll, 4096), big_outlet.extend)
    big_product = bytes(big_outlet)
    print(f"  源卷 {len(big_roll)}B；pack 返步数 {big_n}；"
          f"RTP1 成品 {len(big_product)}B "
          f"({len(big_product) / 1048576:.2f} MiB，上限 32 MiB)")
    assert big_n == n_big
    assert len(big_product) <= 32 * 1024 * 1024

    probes = [(0, 0), (1, -32768), (256, 0), (257, 1),
              (16384, 32767), (n_big - 1, -1), (n_big, 0),
              (n_big, -1), (60000, 1234)]
    worst = 0
    for k, seed in probes:
        m = MeteredRead(big_product)
        got = rt.at(m, k, seed)
        worst = max(worst, m.total_bytes)
        ref = direct_replay(big_steps, k, seed)
        assert got == ref, f"大卷冷查不一致 k={k} seed={seed}: {got} vs {ref}"
        flag = "OK" if m.total_bytes <= rt.COLD_READ_BUDGET else "OVER BUDGET"
        print(f"  at(k={k:>6}, seed={seed:>6}) -> 读数={got[0]:>6}, "
              f"触轨={got[1]:>7}；read 请求合计 {m.total_bytes:>5}B "
              f"/ {m.calls:>4} 次调用  [{flag}]")
        assert m.total_bytes <= rt.COLD_READ_BUDGET
    print(f"  本大卷冷查最大 read 合计 {worst}B <= {rt.COLD_READ_BUDGET}B"
          f"（含头/索引/阈值定位与元数据）。")

    line("DEMO OK：拒件实报 None 且零追加；同一出口续收好卷成功；"
         "冷查正确区分汇合读数下的触轨次数，预算与体积均满足约束。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("DEMO FAILED", file=sys.stderr)
        sys.exit(1)
