"""Read a bounded HDF5 slice via confirmed HTTP 206 responses from Zenodo.

Use the ordinary public download endpoint. Raw file blocks belong in a local
scratch directory, along with derived figures until publication scope is checked.
"""

import argparse
import io
import json
import re
import subprocess
from pathlib import Path

import h5py
import numpy as np


URL = "https://zenodo.org/records/14215115/files/GM2_Lab_240522_160943.h5?download=1"
SIZE = 32124189952
CONFIG_KEYS = ("fStrt", "fStop", "fs", "kf", "TInt", "Tp", "TRampUp", "IsMimoMode")


class RangeReader(io.RawIOBase):
    """Read only the byte intervals requested by the HDF5 file driver."""

    def __init__(self, cache: Path, byte_limit: int, timeout: int = 25):
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.byte_limit = byte_limit
        self.timeout = timeout
        self.position = 0
        self.intervals = []
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = int((0, self.position, SIZE)[whence] + offset)
        if self.position < 0:
            raise OSError("Seek before start")
        return self.position

    def _request(self, start, end):
        length = end - start
        if self.transferred + length > self.byte_limit:
            raise OSError(f"HTTP byte budget exhausted for read {start}:{end}")
        token = f"{start}-{end}"
        body = self.cache / f"{token}.bin"
        headers = self.cache / f"{token}.txt"
        verified = body.with_suffix(".verified")
        if not verified.exists():
            print(f"Read public range {start}:{end}", flush=True)
            result = subprocess.run(
                ["curl.exe", "--ssl-revoke-best-effort", "--silent", "--show-error", "--location",
                 "--max-time", str(self.timeout), "--max-filesize", str(length),
                 "--dump-header", str(headers), "--range", f"{start}-{end-1}",
                 "--output", str(body), URL], capture_output=True, text=True,
            )
            self.transferred += body.stat().st_size if body.exists() else 0
            if result.returncode:
                raise OSError(result.stderr.strip())
            header_text = headers.read_text(errors="replace")
            matches = re.findall(r"content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)", header_text, re.I)
            if (not matches or tuple(map(int, matches[-1])) != (start, end-1, SIZE)
                    or body.stat().st_size != length):
                raise OSError(f"Range provenance mismatch {start}:{end}")
            verified.write_text(f"{URL}\n{start}:{end}/{SIZE}\n", encoding="ascii")
        self.intervals.append((start, end))
        return body.read_bytes()

    def read(self, size=-1):
        if size < 0:
            size = SIZE - self.position
        end = min(self.position + size, SIZE)
        if end <= self.position:
            return b""
        if size <= 8 * 1024:
            cache_start = self.position // 16384 * 16384
            cache_end = min(((end + 16383) // 16384) * 16384, SIZE)
        else:
            cache_start, cache_end = self.position, end
        result = self._request(cache_start, cache_end)[self.position-cache_start:end-cache_start]
        self.position = end
        return result

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--max-mib", type=float, default=8)
    parser.add_argument("--timeout", type=int, default=25)
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    reader = RangeReader(args.cache, int(args.max_mib * 2**20), args.timeout)
    with h5py.File(reader, "r", driver="fileobj") as handle:
        for name in ("Chn1", "ChnTime", "Camera0Time_ms"):
            dataset = handle[name]
            print(json.dumps({"name": name, "shape": dataset.shape, "dtype": str(dataset.dtype),
                              "chunks": dataset.chunks, "filters": dataset.compression,
                              "offset": dataset.id.get_offset()}), flush=True)
        if args.extract:
            # Two complete published hardware blocks, beginning at the first recorded block.
            samples = handle["Chn1"][:128, :]
            timestamps = handle["ChnTime"][:3]
            if samples.shape != (128, 2048) or timestamps.shape != (3,):
                raise ValueError("Unexpected stream shape")
            if np.count_nonzero(samples) == 0 or not np.all(np.diff(timestamps.astype(np.int64)) > 0):
                raise ValueError("The slice is zero-filled or its block clock is not increasing")
            config = {name: float(np.asarray(handle.attrs[name]).item()) for name in CONFIG_KEYS}
            args.extract.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.extract, samples=samples, block_timestamps=timestamps, **config)
            print(json.dumps({"samples": samples.shape, "dtype": str(samples.dtype),
                              "timestamp_deltas_as_stored": np.diff(timestamps.astype(np.int64)).tolist(),
                              "nonzero_samples": int(np.count_nonzero(samples)),
                              "config": config}), flush=True)
    print(json.dumps({"unique_byte_intervals": sorted(set(reader.intervals)),
                      "newly_transferred_bytes": reader.transferred}), flush=True)


if __name__ == "__main__":
    main()
