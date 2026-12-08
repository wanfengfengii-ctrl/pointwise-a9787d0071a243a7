"""Cold prefix replay over an RTP1 finished product.

``at(read, k, seed)`` uses only the injected ``read(offset, n)`` callback; it
never sees the whole product.  The RTP1 index lets it jump over whole big and
small blocks with O(1) map parameters and evaluate each block's seed-dependent
contact count with a handful of i16 binary-search probes.  The final < 256
steps are read as raw increments and simulated directly.
"""

import operator
import struct

from .format import (
    BIG_BLOCK,
    ENTRY_FMT,
    ENTRY_SIZE,
    H_BI_OFF,
    H_BT_OFF,
    H_G,
    H_HLEN,
    H_MAGIC,
    H_N,
    H_RAW_OFF,
    H_S,
    H_SI_OFF,
    H_ST_OFF,
    HEADER_SIZE,
    I16_MAX,
    I16_MIN,
    PRODUCT_MAGIC,
    SMALL_BLOCK,
    clamp_map,
)


def _as_index(name, value):
    """Accept int-like values (including numpy integers via __index__) and
    turn non-integer inputs into ValueError as required by the contract."""
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer") from None


def _read_i16(read, offset):
    raw = read(offset, 2)
    if raw is None or len(raw) != 2:
        raise ValueError("railtrace: read returned fewer than 2 bytes")
    return struct.unpack("<h", raw)[0]


def _count_low_ge(read, base, capacity, x):
    """Count sorted ascending i16 cuts at ``base`` that are >= ``x``.

    A low-contact cut is the largest seed with contact, so the block's low
    contact count for seed ``x`` is the number of cuts ``>= x`` plus the
    block's always-low count.
    """
    lo, hi = 0, capacity
    while lo < hi:
        mid = (lo + hi) >> 1
        cut = _read_i16(read, base + 2 * mid)
        if cut >= x:
            hi = mid
        else:
            lo = mid + 1
    return capacity - lo


def _count_high_le(read, base, capacity, x):
    """Count sorted ascending i16 cuts at ``base`` that are <= ``x``.

    A high-contact cut is the smallest seed with contact, so the block's high
    contact count for seed ``x`` is the number of cuts ``<= x`` plus the
    block's always-high count.
    """
    lo, hi = 0, capacity
    while lo < hi:
        mid = (lo + hi) >> 1
        cut = _read_i16(read, base + 2 * mid)
        if cut <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _replay_raw(read, offset, count, x, touches):
    raw = read(offset, 2 * count)
    if raw is None or len(raw) != 2 * count:
        raise ValueError("railtrace: read returned fewer than raw bytes")
    for (d,) in struct.iter_unpack("<h", raw):
        reached = x + d
        if reached < I16_MIN or reached > I16_MAX:
            touches += 1  # strictly out of the i16 range before clamping
            x = I16_MIN if reached < I16_MIN else I16_MAX
        else:
            x = reached
    return x, touches


def at(read, k, seed):
    k = _as_index("k", k)
    seed = _as_index("seed", seed)

    if seed < I16_MIN or seed > I16_MAX:
        raise ValueError("seed must be an i16 integer in [-32768, 32767]")
    if k < 0:
        raise ValueError("k must be in [0, step count]")

    # Contract: k == 0 needs no product access at all.
    if k == 0:
        return seed, 0

    header = read(0, HEADER_SIZE)
    if header is None or len(header) < HEADER_SIZE:
        raise ValueError("railtrace: cannot read product header")
    if header[H_MAGIC:H_MAGIC + 4] != PRODUCT_MAGIC:
        raise ValueError("railtrace: not an RTP1 finished product")
    if header[H_HLEN] != HEADER_SIZE:
        raise ValueError("railtrace: unsupported product header length")

    n_steps = struct.unpack_from("<I", header, H_N)[0]
    if k > n_steps:
        raise ValueError(f"k={k} is outside the step count {n_steps}")

    big_size = struct.unpack_from("<H", header, H_G)[0] or BIG_BLOCK
    small_size = struct.unpack_from("<H", header, H_S)[0] or SMALL_BLOCK
    raw_off = struct.unpack_from("<I", header, H_RAW_OFF)[0]
    small_idx_off = struct.unpack_from("<I", header, H_SI_OFF)[0]
    big_idx_off = struct.unpack_from("<I", header, H_BI_OFF)[0]
    small_thr_off = struct.unpack_from("<I", header, H_ST_OFF)[0]
    big_thr_off = struct.unpack_from("<I", header, H_BT_OFF)[0]

    x = seed
    touches = 0

    # ---- Whole big blocks: O(1) map summary + threshold binary searches. ----
    n_big_full, rest = divmod(k, big_size)
    if n_big_full:
        index_bytes = read(big_idx_off, n_big_full * ENTRY_SIZE)
        if index_bytes is None or len(index_bytes) != n_big_full * ENTRY_SIZE:
            raise ValueError("railtrace: short big-block index read")
        big_stride = 4 * big_size
        hi_slot_shift = 2 * big_size
        for b in range(n_big_full):
            a_sum, p, q, n_low, n_high, low_always, high_always = (
                struct.unpack_from(ENTRY_FMT, index_bytes, b * ENTRY_SIZE)
            )
            low_base = big_thr_off + b * big_stride
            high_base = low_base + hi_slot_shift
            # Contact counts are evaluated at the block's INCOMING reading.
            touches += low_always
            touches += _count_low_ge(read, low_base, n_low, x)
            touches += high_always
            touches += _count_high_le(read, high_base, n_high, x)
            # The block's output map is clamp(x + A, P, Q).
            x = clamp_map(x + a_sum, p, q)

    # ---- Remainder inside the current big block: whole small blocks + tail.
    n_small_full, tail_steps = divmod(rest, small_size)
    if n_small_full:
        first_small = n_big_full * (big_size // small_size)
        index_off = small_idx_off + first_small * ENTRY_SIZE
        index_bytes = read(index_off, n_small_full * ENTRY_SIZE)
        if index_bytes is None or len(index_bytes) != n_small_full * ENTRY_SIZE:
            raise ValueError("railtrace: short small-block index read")
        small_stride = 4 * small_size
        hi_slot_shift = 2 * small_size
        for j in range(n_small_full):
            b = first_small + j
            a_sum, p, q, n_low, n_high, low_always, high_always = (
                struct.unpack_from(ENTRY_FMT, index_bytes, j * ENTRY_SIZE)
            )
            low_base = small_thr_off + b * small_stride
            high_base = low_base + hi_slot_shift
            touches += low_always
            touches += _count_low_ge(read, low_base, n_low, x)
            touches += high_always
            touches += _count_high_le(read, high_base, n_high, x)
            x = clamp_map(x + a_sum, p, q)

    if tail_steps:
        tail_offset = raw_off + (
            n_big_full * big_size + n_small_full * small_size
        ) * 2
        x, touches = _replay_raw(read, tail_offset, tail_steps, x, touches)

    return x, touches
