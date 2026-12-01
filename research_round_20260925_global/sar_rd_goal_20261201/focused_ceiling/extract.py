"""Extract only the two registered July development VH SLC cohorts from locally cached public archive pieces."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
import zstandard

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DAYS = ("20200706", "20200719")


class Parts(io.RawIOBase):
    def __init__(self, files):
        self.files = iter(files)
        self.active = None
        self.sha = hashlib.sha256()
        self.size = 0

    def read(self, n):
        if n <= 0:
            raise ValueError("Expected a positive streaming read")
        while True:
            if self.active is None:
                part = next(self.files, None)
                if part is None:
                    return b""
                self.active = part.open("rb")
            buf = self.active.read(n)
            if buf:
                self.sha.update(buf)
                self.size += len(buf)
                return buf
            self.active.close()
            self.active = None


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    cache = ROOT/"slc_local/range_cache/train/patches"
    files = sorted(cache.glob("*.bin"))
    assert list(map(lambda f:int(f.stem),files))==list(range(len(files)))
    expected = int((cache/"length.txt").read_text())
    assert sum(f.stat().st_size for f in files)==expected
    owners,products = {},{}
    for day,count in zip(DAYS,(68,364)):
        record = load(ROOT/"third_development_footprint/additional"/day/"private/selection.json")
        ids=record["chart_ids"]
        products[day]=record["product"]
        assert len(ids)==len(set(ids))==count and not owners.keys()&set(ids)
        for k in ids:
            patch=ET.parse(ROOT/"third_development_signal/additional"/day/"private/native"/f"DB_OPENSAR_VD_{k}.xml")
            assert patch.findtext(".//SARData/SARProduct")==products[day]
            owners[k]=day
        (OUT/"private"/day/"slc").mkdir(parents=True,exist_ok=True)
    seen=set()
    kinds=Counter()
    stream=Parts(files)
    with zstandard.ZstdDecompressor().stream_reader(stream,closefd=False) as handle:
        with tarfile.open(fileobj=handle,mode="r|") as tar:
            for m in tar:
                name = re.fullmatch(r"DB_OPENSAR_VD_(\d+)_SLC_VH\.tiff?",Path(m.name).name,re.I)
                if not name or name[1] not in owners:
                    continue
                k=name[1]
                assert k not in seen and m.isfile() and m.size < 4_000_000
                z=tifffile.imread(io.BytesIO(tar.extractfile(m).read()))
                assert z.shape==(512,512) and np.iscomplexobj(z) and np.isfinite(z).all()
                day=owners[k]
                amp=np.abs(z).astype("float32")
                np.save(OUT/"private"/day/"slc"/(k+".npy"),amp,allow_pickle=False)
                kinds[(day,str(z.dtype))]+=1
                seen.add(k)
        while handle.read(1024*1024):
            pass
    assert seen==owners.keys() and stream.size==expected==3709705662
    assert stream.sha.hexdigest()=="f0b7e9d5bdde8078b94446240bdd2bff699d0f697d794f1fbe50f72b0fab9245"
    for day in DAYS:
        assert {f.stem for f in (OUT/"private"/day/"slc").glob("*.npy")}=={k for k,s in owners.items() if s==day}
    summary=dict(source_split="OpenSAR official train",dates=list(DAYS),products=products,
        matching_basis="exact published crop ID, VH SLC suffix, XML parent product, 512x512 finite complex array; amplitude in unchanged row/column order",
        eligible_counts={s:sum(1 for d in owners.values() if d==s) for s in DAYS},
        input_dtypes={k[0]+"/"+k[1]:n for k,n in kinds.items()},compressed_source_bytes=stream.size,
        compressed_sha256=stream.sha.hexdigest(),locally_cached_parts=len(files))
    (OUT/"intake.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(summary,flush=True)


if __name__=="__main__":
    main()
