"""Anonymous, budgeted reads of the public Durban video COG."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import RawIOBase, SEEK_CUR, SEEK_END, SEEK_SET
from threading import Lock

import requests
import tifffile


ITEM = "https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/stac-items/2024/03/ICEYE_KDWN1B_20240305T105517Z_3521349_X23_SLEDF.json"
MIB = 1 << 20
BUDGET = 35 * MIB


class RangeIO(RawIOBase):
    def __init__(self, url, budget=BUDGET):
        super().__init__()
        self.url = url
        self.name = url.rsplit("/", 1)[1]
        response = requests.head(url, timeout=8)
        response.raise_for_status()
        self.size = int(response.headers["Content-Length"])
        self.etag = response.headers["ETag"]
        self.offset = 0
        self.budget = budget
        self.reserved = 0
        self.read_bytes = 0
        self.get_count = 0
        self.lock = Lock()
        self._block = lru_cache(maxsize=64)(self._read_block)

    def tell(self):
        return self.offset

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=SEEK_SET):
        base = {SEEK_SET: 0, SEEK_CUR: self.offset, SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError("Negative TIFF stream offset")
        self.offset = base + offset
        return self.offset

    def interval(self, off, size):
        if off < 0 or size <= 0 or off + size > self.size:
            raise ValueError("Invalid TIFF range")
        end = off + size - 1
        with self.lock:
            if self.reserved + size > self.budget:
                raise RuntimeError("Public compressed scientific transfer budget exhausted")
            self.reserved += size
            self.get_count += 1
        headers = {"Range": f"bytes={off}-{end}", "If-Match": self.etag}
        with requests.get(f"{self.url}?iceye_interval={off}-{end}",
                          headers=headers, stream=True, timeout=16) as response:
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {off}-{end}/{self.size}":
                raise OSError(f"Unexpected TIFF range status {response.status_code}")
            if response.headers.get("ETag") != self.etag:
                raise OSError("TIFF object identity changed between reads")
            got = response.raw.read(size + 1)
        with self.lock:
            self.read_bytes += len(got)
        if len(got) != size:
            raise OSError("Short TIFF range")
        return got

    def _read_block(self, i):
        start = i * 65536
        return self.interval(start, min(self.size - start, 65536))

    def read(self, size=-1):
        end = min(self.size, self.offset + size) if size >= 0 else self.size
        if end <= self.offset:
            return b""
        first, last = self.offset // 65536, (end - 1) // 65536
        data = b"".join(self._block(i) for i in range(first, last + 1))
        old, self.offset = self.offset, end
        return data[old - first * 65536:end - first * 65536]

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def payloads(self, intervals):
        unique = list(dict.fromkeys(intervals))
        if self.reserved + sum(size for _, size in unique) > self.budget:
            raise RuntimeError("Declared tile ranges exceed the remaining scientific byte budget")
        with ThreadPoolExecutor(max_workers=6) as workers:
            return dict(zip(unique, workers.map(lambda pair: self.interval(*pair), unique)))


def open_asset(asset="vid-cog"):
    source = requests.get(ITEM, timeout=10)
    source.raise_for_status()
    item = source.json()
    return item, item["assets"][asset]["href"]


def inspect():
    item, url = open_asset()
    with RangeIO(url) as stream, tifffile.TiffFile(stream) as tif:
        print("pages",len(tif.pages), "series",[(s.shape,s.axes) for s in tif.series])
        p=tif.pages[0]
        print("page", p.shape,p.axes,p.samplesperpixel,p.tilewidth,p.tilelength,p.compression,p.planarconfig,p.predictor)
        print("tags", list(p.tags.keys()), [(tag.name, str(tag.value)[:500]) for tag in p.tags.values()
                    if tag.code in [270, 33550, 33922, 34264,34735,34736,34737,42112,42113]])
        print("counts", len(p.databytecounts),sum(p.databytecounts),stream.reserved)


if __name__ == "__main__":
    inspect()

