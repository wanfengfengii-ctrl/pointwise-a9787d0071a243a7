"""railtrace: pack RT01 tension rolls into an indexed finished product and
replay prefixes from an arbitrary i16 starting reading.

Public entry points
-------------------
pack(chunks, append)
    Single-pass validation of an RT01 source roll delivered as byte chunks and
    append one RTP1 finished product to ``append``.  Returns the step count or
    ``None`` on any rejection (with zero ``append`` calls).

at(read, k, seed)
    Cold query over a finished product reached only through
    ``read(offset, n)``.  Returns ``(reading, rail_contact_count)`` after
    replaying the first ``k`` steps from ``seed``.

The finished product format is documented in ``FORMAT.md``.
"""

from .format import (
    BIG_BLOCK,
    COLD_READ_BUDGET,
    ENTRY_SIZE,
    HEADER_SIZE,
    I16_MAX,
    I16_MIN,
    MAX_STEPS,
    PRODUCT_MAGIC,
    PRODUCT_VERSION,
    RT01_MAGIC,
    SMALL_BLOCK,
    build_product,
)
from .pack import pack
from .query import at
from .rt01 import chunk_bytes, encode_rt01

__version__ = "1.0.0"

__all__ = [
    "pack",
    "at",
    "build_product",
    "encode_rt01",
    "chunk_bytes",
    "RT01_MAGIC",
    "PRODUCT_MAGIC",
    "PRODUCT_VERSION",
    "HEADER_SIZE",
    "ENTRY_SIZE",
    "SMALL_BLOCK",
    "BIG_BLOCK",
    "MAX_STEPS",
    "I16_MIN",
    "I16_MAX",
    "COLD_READ_BUDGET",
]
