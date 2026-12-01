"""Read three VH annotation XML files from a public Sentinel-1 SAFE ZIP using byte ranges."""

import argparse
import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

import requests


REVISION = "aa7bb6c451baa2da5d282e224d9ee4f5e95631f5"
DATASET = "ConnorLuckettDSTG/SARFish"


class RemoteSlice(io.RawIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.offset = 0
        self.cache = []
        self.transferred = 0
        self.session = requests.Session()
        self.session.trust_env = True

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, self.size)[whence] + offset
        if self.offset < 0:
            raise OSError("Negative ZIP seek")
        return self.offset

    def tell(self):
        return self.offset

    def seekable(self):
        return True

    def read(self, n=-1):
        start = self.offset
        stop = self.size if n < 0 else min(start + n, self.size)
        if stop <= start:
            return b""
        if stop-start > 3_000_000:
            raise ValueError("Requested byte interval exceeds the metadata-only limit")
        for first, data in self.cache:
            if first <= start and stop <= first + len(data):
                self.offset = stop
                return data[start-first:stop-first]
        first = max(0, start - 4096)
        last = min(self.size - 1, max(first + 131071, stop - 1))
        headers = {"Range": f"bytes={first}-{last}", "Accept-Encoding":"identity"}
        with self.session.get(self.url, params={"safe_annotation_range":f"{first}-{last}"}, headers=headers,
                              stream=True, timeout=(12,40)) as resp:
            resp.raise_for_status()
            if resp.status_code != 206 or resp.headers.get("Content-Range") != f"bytes {first}-{last}/{self.size}":
                raise ValueError("Archive endpoint did not serve the requested range")
            data = resp.content
        if len(data) != last-first+1:
            raise ValueError("Truncated archive range")
        self.cache.append((first, data))
        self.transferred += len(data)
        self.offset = stop
        return data[start-first:stop-first]


def fetch_one(entry, root, polarization="vh"):
    product = Path(entry["path"]).name.removesuffix(".SAFE.zip")
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{entry['path']}"
    remote = RemoteSlice(url, entry["size"])
    out = root / product
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(remote) as archive:
        pattern = rf"\.SAFE/annotation/s1[ab]-iw[123]-slc-{polarization}-[^/]+\.xml$"
        files = [x for x in archive.namelist() if re.search(pattern,x,re.I)]
        if len(files) != 3:
            raise ValueError("Missing SAFE annotation files")
        result = {}
        for name in files:
            raw = archive.read(name)
            hdr = ET.fromstring(raw).find("adsHeader")
            swath = hdr.findtext("swath").upper()
            if hdr.findtext("polarisation").lower() != polarization or swath in result:
                raise ValueError("Unexpected measurement annotation")
            (out / (swath + ".xml")).write_bytes(raw)
            result[swath] = {"zip_member":name,"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
    return {"product":product,"archive":url,"archive_size":entry["size"],"http_bytes":remote.transferred,"annotations":result}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--products", nargs="+", required=True)
    cli.add_argument("--polarization", choices=["vh","vv"],default="vh")
    args = cli.parse_args()
    response = requests.get(f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}/SLC/validation",
                            params={"limit":1000},timeout=20)
    response.raise_for_status()
    entries = [r for r in response.json() if Path(r["path"]).name.removesuffix(".SAFE.zip") in args.products]
    if len(entries) != len(set(args.products)):
        raise ValueError("Could not identify all SAFE archives in the original SARFish partition")
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(lambda entry:fetch_one(entry,args.output,args.polarization),entries))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
