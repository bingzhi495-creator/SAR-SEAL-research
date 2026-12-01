"""Generate matching VV projections from the complete public archive for a fixed train/val cohort."""
import argparse
import io
import json
from pathlib import Path
import re
import tarfile
from xml.etree import ElementTree as ET

import numpy as np


def main(a):
    ids = {p.stem for p in a.cohort.glob("*.npy") if p.stem.isdigit()}
    if not ids or (a.split=="val" and len(ids)!=311):
        raise ValueError("Unexpected dual-pol cohort")
    if a.project:
        from phase_projection import project
        rec=json.loads(a.selection.read_text(encoding="utf-8"))["selected"]
        a.output.mkdir(parents=True,exist_ok=True)
        for idx in sorted(ids):
            xml=ET.parse(a.cache/(idx+".xml")).getroot()
            rc=np.load(a.cache/(idx+".npy"),allow_pickle=False)
            amp=project(rc,xml,a.safe,rec["sign"],rec["migrate"])
            temp=a.output/(idx+".tmp.npy")
            np.save(temp,amp,allow_pickle=False)
            temp.replace(a.output/(idx+".npy"))
        print("Projected",a.split,len(ids),flush=True)
        return
    import zstandard
    from scan_publisher_nonship import Snapshot
    a.cache.mkdir(parents=True,exist_ok=True)
    root = a.intake/"range_cache"/a.split
    with zstandard.ZstdDecompressor().stream_reader(Snapshot(root/"labels"),closefd=False) as rd:
        with tarfile.open(fileobj=rd,mode="r|") as tar:
            xml={}
            for m in tar:
                k=re.fullmatch(r"DB_OPENSAR_VD_(\d+)\.xml",Path(m.name).name)
                if k and k[1] in ids:
                    xml[k[1]]=tar.extractfile(m).read()
    if set(xml)!=ids:
        raise ValueError("Missing dual-pol metadata")
    seen=set()
    with zstandard.ZstdDecompressor().stream_reader(Snapshot(root/"range_compressed_rescaled"),closefd=False) as rd:
        with tarfile.open(fileobj=rd,mode="r|") as tar:
            for m in tar:
                k=re.fullmatch(r"s1[a-z]-iw-raw-s-vv-.*-VD_(\d+)_rescaled\.npy",Path(m.name).name)
                if not k or k[1] not in ids:
                    continue
                idx=k[1]
                if idx in seen:
                    raise ValueError("Duplicate VV measurement "+idx)
                path=a.cache/(idx+".npy")
                if not path.is_file():
                    data=tar.extractfile(m).read()
                    arr=np.load(io.BytesIO(data),allow_pickle=False)
                    if not np.iscomplexobj(arr) or arr.shape[1]!=512 or not np.isfinite(arr).all():
                        raise ValueError("Invalid public VV array")
                    temp=a.cache/(idx+".tmp")
                    temp.write_bytes(data)
                    temp.replace(path)
                (a.cache/(idx+".xml")).write_bytes(xml[idx])
                seen.add(idx)
    if seen!=ids:
        raise ValueError("Incomplete VV "+str(len(seen)))
    print("Completed",a.split,len(seen))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cohort","intake","safe","selection","output","cache"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--split",choices=("train","val"),required=True)
    p.add_argument("--project",action="store_true")
    main(p.parse_args())
