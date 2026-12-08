"""RT01 source-roll packing.

``pack(chunks, append)`` makes exactly one single pass over ``chunks`` (an
iterable of ``bytes`` pieces, each at most 4096 bytes by convention; empty
pieces are ignored), reassembles the roll, and validates it:

    magic "RT01" | u32LE step count N (1..1048576)
    | N * i16LE increments | u32LE CRC32 over every preceding byte

On a good roll it builds the public RTP1 finished product and calls
``append(product)`` exactly once, returning ``N``.  Any rejection (bad magic,
illegal step count, truncation, CRC mismatch or trailing bytes) returns
``None`` and never calls ``append``, so the same outlet keeps working for
later good rolls.
"""

import struct
import zlib

from .format import MAX_STEPS, RT01_MAGIC, build_product


def pack(chunks, append):
    # Single pass over the chunk iterable; empty chunks are naturally ignored.
    source = bytearray()
    for chunk in chunks:
        if chunk:
            source.extend(chunk)

    # Need at least magic + step count.
    if len(source) < 8 or bytes(source[:4]) != RT01_MAGIC:
        return None

    n_steps = struct.unpack_from("<I", source, 4)[0]
    if n_steps < 1 or n_steps > MAX_STEPS:
        return None

    body_len = 8 + 2 * n_steps          # magic + count + increments
    roll_len = body_len + 4             # plus CRC32
    if len(source) < roll_len:
        return None                     # truncated
    if len(source) > roll_len:
        return None                     # trailing bytes

    crc_stored = struct.unpack_from("<I", source, body_len)[0]
    crc_actual = zlib.crc32(memoryview(source)[:body_len]) & 0xFFFFFFFF
    if crc_stored != crc_actual:
        return None                     # bad CRC

    increments = bytes(source[8:body_len])
    product = build_product(increments)

    # One append with the complete finished product; failures above never reach.
    append(product)
    return n_steps
