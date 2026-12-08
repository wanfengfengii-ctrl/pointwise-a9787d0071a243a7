"""Constants and the public RTP1 finished-product builder.

The format is little-endian throughout.  See ``FORMAT.md`` for the full
specification; the short version:

* a fixed 48-byte header (magic ``RTP1`` + layout offsets/counts);
* the original little-endian i16 increment bytes (raw tail replay);
* a small-block index (one 16-byte entry per ``SMALL_BLOCK`` steps);
* a big-block index   (one 16-byte entry per ``BIG_BLOCK`` steps);
* per-block sorted i16 contact-threshold slots (small then big regions).

Every structure needed by ``at`` is reachable through ``read(offset, n)`` and
a worst-case cold query touches well under 16 KiB of bytes.
"""

import struct

# --- Source roll (RT01) -----------------------------------------------------
RT01_MAGIC = b"RT01"
MAX_STEPS = 1_048_576  # 2**20

# --- Finished product (RTP1, public format version 1) -----------------------
PRODUCT_MAGIC = b"RTP1"
PRODUCT_VERSION = 1
HEADER_SIZE = 48

# Block geometry.  BIG_BLOCK must be an exact multiple of SMALL_BLOCK.
SMALL_BLOCK = 256
BIG_BLOCK = 16_384
BIG_DIV_SMALL = BIG_BLOCK // SMALL_BLOCK  # 64

# i16 tension-reading range; clamping is inclusive on both ends.
I16_MIN = -32_768
I16_MAX = 32_767

# The task's cold-query read budget (bytes requested through ``read``).
COLD_READ_BUDGET = 16 * 1024

# Index entry:
#   i   A   : raw signed sum of the block's increments            (i32 LE)
#   h   P   : final clamped state of a walk seeded at I16_MIN     (i16 LE)
#   h   Q   : final clamped state of a walk seeded at I16_MAX     (i16 LE)
#   H   el  : number of effective (in-domain) low-cut thresholds
#   H   eh  : number of effective (in-domain) high-cut thresholds
#   H   al  : number of always-low-contact steps in the block
#   H   ah  : number of always-high-contact steps in the block
ENTRY_FMT = "<ihhHHHH"
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)
assert ENTRY_SIZE == 16

# Header field offsets (all multi-byte integers are little-endian).
H_MAGIC = 0      # 4s  RTP1
H_VERSION = 4    # B   format version
H_HLEN = 5       # B   header length (48)
H_RESERVED = 6   # H   zero
H_N = 8          # I   total step count N
H_G = 12         # H   big block size
H_S = 14         # H   small block size
H_RAW_OFF = 16   # I   offset of raw i16 increment region
H_RAW_LEN = 20   # I   byte length of raw region (2*N)
H_SI_OFF = 24    # I   small-block index offset
H_SI_CNT = 28    # I   number of full small blocks (N // SMALL_BLOCK)
H_BI_OFF = 32    # I   big-block index offset
H_BI_CNT = 36    # I   number of full big blocks (N // BIG_BLOCK)
H_ST_OFF = 40    # I   small threshold region offset
H_BT_OFF = 44    # I   big threshold region offset


def clamp_map(value, low, high):
    """Clamp ``value`` to the inclusive interval ``[low, high]``."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def analyze_block(inc, first_step, count):
    """Analyze one block of ``count`` consecutive increments.

    ``inc`` is the raw little-endian i16 increment region (2*N bytes) and
    ``first_step`` is the block's first step index.

    The saturated-addition map of the block is::

        F(x) = clamp(x + A, P, Q)

    where ``A`` is the raw increment sum and ``(P, Q)`` are the block's
    folded states starting from the i16 boundaries.  For contact counting,
    every step contributes one low-contact seed cut and one high-contact
    seed cut; cuts outside the seed domain collapse to an always/never count
    and the in-domain cuts are returned sorted as i16 values.

    Returns ``(entry_tuple, low_cuts_sorted, high_cuts_sorted)``.
    """
    sum_a = 0
    p = I16_MIN
    q = I16_MAX
    low_cuts = []
    high_cuts = []
    low_always = 0
    high_always = 0

    byte_base = first_step * 2
    for j in range(count):
        (d,) = struct.unpack_from("<h", inc, byte_base + 2 * j)

        # Before this step the prefix map is y = clamp(x + A, p, q).
        # Low contact: y + d < I16_MIN  <=>  y < Tl, Tl = I16_MIN - d.
        t_low = I16_MIN - d
        if t_low <= p:
            pass  # never: y >= p >= t_low
        elif t_low > q:
            low_always += 1  # always: y <= q < t_low
        else:
            cut = t_low - sum_a - 1  # largest seed x with x <= cut
            if cut > I16_MAX:
                low_always += 1
            elif cut < I16_MIN:
                pass  # never for any domain seed
            else:
                low_cuts.append(cut)

        # High contact: y + d > I16_MAX  <=>  y > Th, Th = I16_MAX - d.
        t_high = I16_MAX - d
        if t_high < p:
            high_always += 1  # always: y >= p > t_high
        elif t_high >= q:
            pass  # never: y <= q <= t_high
        else:
            cut = t_high - sum_a + 1  # smallest seed x with x >= cut
            if cut < I16_MIN:
                high_always += 1
            elif cut > I16_MAX:
                pass  # never for any domain seed
            else:
                high_cuts.append(cut)

        sum_a += d
        p = clamp_map(p + d, I16_MIN, I16_MAX)
        q = clamp_map(q + d, I16_MIN, I16_MAX)

    low_cuts.sort()
    high_cuts.sort()
    entry = (
        sum_a,
        p,
        q,
        len(low_cuts),
        len(high_cuts),
        low_always,
        high_always,
    )
    return entry, low_cuts, high_cuts


def build_product(increments):
    """Build the RTP1 finished product bytes for raw i16 ``increments``.

    ``increments`` must be exactly ``2*N`` little-endian signed i16 bytes with
    ``1 <= N <= MAX_STEPS``.  The result is at most about 10.1 MiB for the
    largest legal roll, comfortably inside the 32 MiB product limit.
    """
    raw_len = len(increments)
    if raw_len % 2 != 0:
        raise ValueError("increment region must contain whole i16 values")
    n_steps = raw_len // 2
    if not (1 <= n_steps <= MAX_STEPS):
        raise ValueError("step count out of range")

    n_small = n_steps // SMALL_BLOCK
    n_big = n_steps // BIG_BLOCK

    raw_off = HEADER_SIZE
    small_idx_off = raw_off + raw_len
    big_idx_off = small_idx_off + ENTRY_SIZE * n_small
    small_thr_off = big_idx_off + ENTRY_SIZE * n_big
    small_stride = 4 * SMALL_BLOCK          # lo slots + hi slots, i16 each
    big_thr_off = small_thr_off + n_small * small_stride
    big_stride = 4 * BIG_BLOCK
    total_size = big_thr_off + n_big * big_stride

    if total_size > 32 * 1024 * 1024:
        raise ValueError("finished product exceeds 32 MiB")

    product = bytearray(total_size)

    header = bytearray(HEADER_SIZE)
    header[H_MAGIC:H_MAGIC + 4] = PRODUCT_MAGIC
    header[H_VERSION] = PRODUCT_VERSION
    header[H_HLEN] = HEADER_SIZE
    struct.pack_into("<H", header, H_RESERVED, 0)
    struct.pack_into("<I", header, H_N, n_steps)
    struct.pack_into("<H", header, H_G, BIG_BLOCK)
    struct.pack_into("<H", header, H_S, SMALL_BLOCK)
    struct.pack_into("<I", header, H_RAW_OFF, raw_off)
    struct.pack_into("<I", header, H_RAW_LEN, raw_len)
    struct.pack_into("<I", header, H_SI_OFF, small_idx_off)
    struct.pack_into("<I", header, H_SI_CNT, n_small)
    struct.pack_into("<I", header, H_BI_OFF, big_idx_off)
    struct.pack_into("<I", header, H_BI_CNT, n_big)
    struct.pack_into("<I", header, H_ST_OFF, small_thr_off)
    struct.pack_into("<I", header, H_BT_OFF, big_thr_off)
    product[0:HEADER_SIZE] = header

    product[raw_off:raw_off + raw_len] = increments

    # Small blocks: index entries and fixed-stride threshold slots.
    for b in range(n_small):
        entry, low_cuts, high_cuts = analyze_block(
            increments, b * SMALL_BLOCK, SMALL_BLOCK
        )
        struct.pack_into(
            ENTRY_FMT, product, small_idx_off + b * ENTRY_SIZE, *entry
        )
        base = small_thr_off + b * small_stride
        for j, cut in enumerate(low_cuts):
            struct.pack_into("<h", product, base + 2 * j, cut)
        hi_base = base + 2 * SMALL_BLOCK
        for j, cut in enumerate(high_cuts):
            struct.pack_into("<h", product, hi_base + 2 * j, cut)

    # Big blocks.
    for b in range(n_big):
        entry, low_cuts, high_cuts = analyze_block(
            increments, b * BIG_BLOCK, BIG_BLOCK
        )
        struct.pack_into(
            ENTRY_FMT, product, big_idx_off + b * ENTRY_SIZE, *entry
        )
        base = big_thr_off + b * big_stride
        for j, cut in enumerate(low_cuts):
            struct.pack_into("<h", product, base + 2 * j, cut)
        hi_base = base + 2 * BIG_BLOCK
        for j, cut in enumerate(high_cuts):
            struct.pack_into("<h", product, hi_base + 2 * j, cut)

    return bytes(product)
