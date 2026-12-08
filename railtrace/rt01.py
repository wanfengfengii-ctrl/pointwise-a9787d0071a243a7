"""Helpers for constructing RT01 source rolls (used by verify/demo and useful
as public examples of the source format)."""

import struct
import zlib

from .format import MAX_STEPS, RT01_MAGIC


def encode_rt01(steps, *, magic=RT01_MAGIC, count=None, crc=None,
                trailing=b"", corrupt_crc=False):
    """Encode an RT01 roll from a sequence of integer increments.

    ``steps`` must fit i16.  ``count`` overrides the declared u32 step count
    (for illegal-count tests); ``crc`` overrides the stored CRC;
    ``corrupt_crc`` flips the stored CRC; ``trailing`` appends extra bytes.
    """
    values = list(steps)
    declared = len(values) if count is None else count
    body = bytearray()
    body += magic
    body += struct.pack("<I", declared & 0xFFFFFFFF)
    for d in values:
        if not (-32768 <= d <= 32767):
            raise ValueError("increment out of i16 range")
        body += struct.pack("<h", d)
    if crc is None:
        crc_value = zlib.crc32(bytes(body)) & 0xFFFFFFFF
        if corrupt_crc:
            crc_value ^= 0x01020304
    else:
        crc_value = crc & 0xFFFFFFFF
    roll = bytes(body) + struct.pack("<I", crc_value)
    if trailing:
        roll += trailing
    return roll


def chunk_bytes(data, size=4096, *, empty_positions=()):
    """Split ``data`` into ``size``-byte chunks, optionally inserting empty
    ``b""`` pieces at the given output positions (for stream-fidelity tests).
    """
    pieces = [data[i:i + size] for i in range(0, len(data), size)]
    if empty_positions:
        out = []
        for idx, piece in enumerate(pieces):
            if idx in empty_positions:
                out.append(b"")
            out.append(piece)
        if len(pieces) in empty_positions:
            out.append(b"")
        return out
    return pieces
