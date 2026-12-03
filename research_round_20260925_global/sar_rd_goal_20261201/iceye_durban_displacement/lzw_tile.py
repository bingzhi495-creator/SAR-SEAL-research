"""Decode a TIFF LZW tile through system libtiff without a disk image."""
import ctypes as C
from contextlib import nullcontext
from ctypes.util import find_library
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import struct
import sys

import numpy as np


READ = C.CFUNCTYPE(C.c_ssize_t, C.c_void_p, C.c_void_p, C.c_ssize_t)
SEEK = C.CFUNCTYPE(C.c_uint64, C.c_void_p, C.c_uint64, C.c_int)
CLOSE = C.CFUNCTYPE(C.c_int, C.c_void_p)
SIZE = C.CFUNCTYPE(C.c_uint64, C.c_void_p)
MAP = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_void_p)
UNMAP = C.CFUNCTYPE(None, C.c_void_p, C.c_void_p, C.c_uint64)


@lru_cache
def lib():
    windows_bin = Path(sys.prefix) / "Library" / "bin"
    scope = os.add_dll_directory(str(windows_bin)) if os.name == "nt" and windows_bin.is_dir() else nullcontext()
    with scope:
        loc = windows_bin / "libtiff.dll"
        library = C.CDLL(str(loc) if loc.is_file() else find_library("tiff"))
    library.TIFFClientOpen.argtypes = [
        C.c_char_p, C.c_char_p, C.c_void_p, READ, READ, SEEK, CLOSE, SIZE, MAP, UNMAP]
    library.TIFFClientOpen.restype = C.c_void_p
    library.TIFFReadEncodedTile.argtypes = [C.c_void_p, C.c_uint32, C.c_void_p, C.c_ssize_t]
    library.TIFFReadEncodedTile.restype = C.c_ssize_t
    library.TIFFClose.argtypes = [C.c_void_p]
    library.TIFFClose.restype = None
    return library


def tiff_header(shape, length):
    rows, cols, bands = shape
    # Wrap the encoded tile with baseline little-endian TIFF directory fields.
    fields = {
        256: (4, [cols]), 257: (4, [rows]), 258: (3, [16] * bands),
        259: (3, [5]), 262: (3, [1]), 277: (3, [bands]), 284: (3, [1]),
        322: (4, [cols]), 323: (4, [rows]), 324: (4, [0]), 325: (4, [length]),
    }
    if bands > 1:
        fields[338] = (3, [0] * (bands - 1))
    extra_at = 8 + 2 + 12 * len(fields) + 4
    fixed, additional = bytearray(), bytearray()
    for tag, (kind, values) in sorted(fields.items()):
        packed = struct.pack("<" + {3: "H", 4: "I"}[kind] * len(values), *values)
        fixed.extend(struct.pack("<HHI", tag, kind, len(values)))
        if tag == 324:
            offset_slot = len(fixed)
        if len(packed) > 4:
            fixed.extend(struct.pack("<I", extra_at + len(additional)))
            additional.extend(packed)
        else:
            fixed.extend(packed.ljust(4, b"\0"))
    fixed[offset_slot:offset_slot + 4] = struct.pack("<I", extra_at + len(additional))
    return b"II*\0" + struct.pack("<IH", 8, len(fields)) + fixed + b"\0"*4 + additional


def decode(raw, shape):
    stream = BytesIO(tiff_header(shape, len(raw)) + raw)
    length = stream.getbuffer().nbytes
    stream.seek(0)

    @READ
    def read(_fd, out, count):
        data = stream.read(count)
        C.memmove(out, data, len(data))
        return len(data)

    @SEEK
    def seek(_fd, offset, whence):
        return stream.seek(C.c_int64(offset).value, whence)

    library = lib()
    callbacks = (read, READ(lambda *args: -1), seek, CLOSE(lambda *args: 0),
                 SIZE(lambda *args: length), MAP(lambda *args: 0), UNMAP(lambda *args: None))
    handle = library.TIFFClientOpen(b"public TIFF segment in memory", b"rm", None, *callbacks)
    if not handle:
        raise RuntimeError("libtiff could not open the in-memory TIFF segment")
    out = np.empty(shape, dtype=np.uint16, order="C")
    try:
        decoded = library.TIFFReadEncodedTile(handle, 0, out.ctypes.data, out.nbytes)
        if decoded != out.nbytes:
            raise ValueError("TIFF LZW decompression did not produce the declared shape")
    finally:
        library.TIFFClose(handle)
    return out

