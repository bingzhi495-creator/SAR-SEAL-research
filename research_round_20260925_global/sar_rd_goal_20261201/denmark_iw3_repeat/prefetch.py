"""Prefetch the later stripes of an admitted public burst, without reading run outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import zstandard

from prepare import LOCAL, ROOT, intake, roster
import sys
sys.path.insert(0,str(ROOT))
from acquire_positive import PublicSession, write_atomic


def packet_headers(group):
    if group not in roster()[1]:
        raise ValueError("Unregistered burst")
    folder = LOCAL / str(group)
    folder.mkdir(parents=True, exist_ok=True)
    base = intake.HUB + f"burst_{group}/"
    for name in ("echo/zarr.json", "zarr.json"):
        dest = folder / ("archive_" + name.replace("/", "_"))
        if dest.exists():
            continue
        url = base + name
        with PublicSession() as session:
            r = session.get(url, headers={"Range":"bytes=0-0", "Accept-Encoding":"identity"}, timeout=(10,30))
            r.raise_for_status()
            if r.status_code != 206 or not r.headers["Content-Range"].startswith("bytes 0-0/"):
                raise ValueError("Public object does not support exact byte ranges")
            length = int(r.headers["Content-Range"].split("/")[-1])
        def fetch(start):
            end = min(start + 131072, length) - 1
            for attempt in range(4):
                try:
                    with PublicSession() as session:
                        r = session.get(url, headers={"Range":f"bytes={start}-{end}", "Accept-Encoding":"identity"}, timeout=(8,25))
                        r.raise_for_status()
                        if r.headers.get("Content-Range") != f"bytes {start}-{end}/{length}" or len(r.content) != end-start+1:
                            raise ValueError("Public object byte range mismatch")
                        return r.content
                except OSError:
                    if attempt == 3:
                        raise
        with ThreadPoolExecutor(5) as pool:
            content = b"".join(pool.map(fetch, range(0, length, 131072)))
        parsed = json.loads(content)
        if name.startswith("echo"):
            assert parsed["shape"][0] == 1410
        else:
            assert len(parsed["attributes"]["metadata"]) == 1410
        write_atomic(dest, content)
        print("public metadata ready", group, name, length, flush=True)


def run(group,first):
    if group not in roster()[1]:
        raise ValueError("Unregistered burst")
    base=intake.HUB+f"burst_{group}/echo/"
    with PublicSession() as s:
        r=s.get(base+"zarr.json",timeout=(10,30))
        r.raise_for_status()
        meta=r.json()
    rows,cols=meta["shape"]
    h,w=meta["chunk_grid"]["configuration"]["chunk_shape"]
    if meta["data_type"]!="complex64" or rows!=1410 or [v["name"] for v in meta["codecs"]]!=["bytes","zstd"]:
        raise ValueError("Unexpected archive encoding")
    folder=LOCAL/str(group)/"echo_chunks"
    folder.mkdir(parents=True,exist_ok=True)
    def obtain(pair):
        i,j=pair
        target=folder/f"{i}_{j}.bin"
        if target.is_file():
            return
        for attempt in range(3):
            try:
                with PublicSession() as s:
                    r=s.get(base+f"c/{i}/{j}",timeout=(10,30))
                    r.raise_for_status()
                    content=r.content
                if len(zstandard.ZstdDecompressor().decompress(content,max_output_size=h*w*8))!=h*w*8:
                    raise ValueError("Incomplete public archive chunk")
                with tempfile.NamedTemporaryFile(dir=folder,suffix=".prefetch",delete=False) as tmp:
                    tmp.write(content)
                    temp=Path(tmp.name)
                try:
                    if not target.exists():
                        os.replace(temp,target)
                finally:
                    temp.unlink(missing_ok=True)
                return
            except OSError:
                if attempt==2:
                    raise
    keys=[(i,j) for i in reversed(range(first,(rows+h-1)//h)) for j in range((cols+w-1)//w)]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(obtain,keys))
    print("public chunk range ready",group,len(keys))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",type=int)
    p.add_argument("--first-stripe",type=int,default=1)
    p.add_argument("--headers-only",action="store_true")
    args=p.parse_args()
    if args.headers_only:
        packet_headers(args.group)
    else:
        run(args.group,args.first_stripe)
