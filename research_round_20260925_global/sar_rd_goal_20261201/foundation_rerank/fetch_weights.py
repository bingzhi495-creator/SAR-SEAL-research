"""Retrieve the pinned Sentinel-1 ResNet50 weight bytes and verify the publisher digest."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import requests

URL="https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco/resolve/78659dc90b7b27c97bd381380f8dcbb834c64359/resnet50_sentinel1_all_moco.pth"
SHA256="906e4356da0ff06ce0388cba50dd4f310ba6abbee706c5303c129d8aead98082"
SIZE=94349125


def get(bounds):
    low,high=bounds
    headers={"Range":f"bytes={low}-{high}","Accept-Encoding":"identity"}
    for attempt in range(3):
        try:
            r=requests.get(URL,params={"interval":f"{low}-{high}","attempt":attempt},headers=headers,timeout=(12,35))
            r.raise_for_status()
            if r.headers.get("Content-Range")!=f"bytes {low}-{high}/{SIZE}" or len(r.content)!=high-low+1:
                raise ValueError("Invalid response range")
            return r.content
        except requests.RequestException:
            if attempt==2:
                raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    path=p.parse_args().output
    if not path.is_file():
        blocks=[(i,min(i+2**21,SIZE)-1) for i in range(0,SIZE,2**21)]
        with ThreadPoolExecutor(8) as pool:
            payload=b"".join(pool.map(get,blocks))
        if hashlib.sha256(payload).hexdigest()!=SHA256:
            raise ValueError("Download SHA-256 mismatch")
        path.parent.mkdir(exist_ok=True,parents=True)
        part=path.with_suffix(".chunks");part.write_bytes(payload);part.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA256:
        raise ValueError("Cached checkpoint mismatch")
    print(SHA256)
