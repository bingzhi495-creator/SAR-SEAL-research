"""Download the fixed date's official public archive and metadata; no echo samples."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("SAR_INVENTORY_CACHE", str(HERE / "catalog_cache")))
DAY = "2024-10-26"
ZARR = "s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr"
BUCKET = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
AIS = f"http://aisdata.ais.dk/2024/aisdk-{DAY}.zip"
OCEAN = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_ocean.geojson"
EEZ = "https://geo.vliz.be/geoserver/MarineRegions/ows?" + urlencode({
    "service": "WFS", "version": "1.0.0", "request": "GetFeature",
    "typeName": "MarineRegions:eez", "outputFormat": "application/json", "CQL_FILTER": "mrgid=5674",
})


def request(url, offset=None, stop=None, timeout=75):
    headers = {"User-Agent": "Public-SAR-Study/1.0"}
    if offset is not None:
        headers["Range"] = f"bytes={offset}-{stop}"
    for trial in range(4):
        try:
            return urlopen(Request(url, headers=headers), timeout=timeout)
        except OSError:
            if trial == 3:
                raise
            sleep(1 + trial)


def metadata(name, url):
    path = CACHE / name
    if not path.exists():
        with request(url) as reply:
            content = reply.read()
        json.loads(content)
        path.write_bytes(content)
    return json.loads(path.read_text(encoding="utf-8"))


def download_day():
    dest = CACHE / f"aisdk-{DAY}.zip"
    with request(AIS, 0, 0) as reply:
        total = int(reply.headers["Content-Range"].split("/")[-1])
    if dest.is_file() and dest.stat().st_size == total:
        return
    block_size = 4 << 20

    def block(start):
        end = min(total, start + block_size) - 1
        for attempt in range(4):
            try:
                with request(AIS + f"?inventory_block={start}", start, end) as reply:
                    if reply.headers["Content-Range"] != f"bytes {start}-{end}/{total}":
                        raise ValueError("Invalid download range")
                    data = reply.read()
                    if len(data) != end - start + 1:
                        raise OSError("Truncated range")
                    return data
            except OSError:
                if attempt == 3:
                    raise

    part = dest.with_suffix(".part")
    previous = part.stat().st_size if part.exists() else 0
    offset = previous // block_size * block_size
    if offset:
        with part.open("rb") as f:
            f.seek(offset - block_size)
            assert f.read(block_size) == block(offset - block_size)
    with part.open("r+b" if previous else "wb") as f, ThreadPoolExecutor(max_workers=8) as pool:
        f.seek(offset)
        f.truncate()
        for data in pool.map(block, range(offset, total, block_size)):
            f.write(data)
    part.replace(dest)
    print("Downloaded archived day bytes", total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    if args.archive:
        download_day()
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = [
                pool.submit(metadata, "ocean.json", OCEAN),
                pool.submit(metadata, "vliz.json", EEZ),
                pool.submit(metadata, "root.json", BUCKET + ZARR + "/zarr.json"),
                pool.submit(metadata, "burst0.json", BUCKET + ZARR + "/burst_0/zarr.json"),
            ]
            for task in tasks:
                task.result()


if __name__ == "__main__":
    main()
