"""Prefetch the later stripes of an admitted public burst, without reading run outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile

import zstandard

from prepare import LOCAL, ROOT, intake, roster
import sys
sys.path.insert(0,str(ROOT))
from acquire_positive import PublicSession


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
    args=p.parse_args()
    run(args.group,args.first_stripe)
