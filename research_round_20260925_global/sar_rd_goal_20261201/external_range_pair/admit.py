"""Download bounded prefixes of public flood-task archives and admit co-observed, complex VH images."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time
from xml.etree import ElementTree as ET

import numpy as np
import requests
import tifffile
import zstandard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_rd_band_alignment"))
from alignment import rd_view, write
sys.path.insert(0, str(HERE.parent / "native_rd_focus_transfer"))
from focus_inputs import source_image

SOURCE = "https://huggingface.co/datasets/opensar-insight/flood-detection-dataset"
REV = "dbe993776c6f1f42ae010a9ec2fb7f6063dc2df1"
MIB = 2**20
SIZES = {"val": {"labels":63441207, "patches":721161719, "range_compressed_rescaled":2201032678},
         "test":{"labels":688476, "patches":315022825, "range_compressed_rescaled":1037013145}}


def download(args):
    cache, split, kind, count = args
    length = min(SIZES[split][kind], count)
    p = cache / f"{split}_{kind}_{length}.zst"
    if p.exists() and p.stat().st_size == length:
        return p
    url = f"{SOURCE}/resolve/{REV}/{split}/{split}_{kind}.tar.zst"
    tmp = p.with_suffix(".part")
    position = tmp.stat().st_size if tmp.exists() else 0
    with tmp.open("ab") as out:
        while position < length:
            stop = min(length, position + 16*MIB) - 1
            for trial in range(4):
                try:
                    header = {"Range": f"bytes={position}-{stop}"}
                    with requests.get(url, params={"part":f"{position}-{stop}"}, headers=header, timeout=(10,45),stream=True) as r:
                        r.raise_for_status()
                        cr = r.headers.get("Content-Range")
                        expected = f"bytes {position}-{stop}/{SIZES[split][kind]}"
                        assert cr == expected, (split, kind, r.status_code, cr)
                        b = r.content
                        assert len(b) == stop-position+1
                    out.write(b)
                    out.flush()
                    position = stop+1
                    break
                except (requests.RequestException, AssertionError):
                    if trial==3:raise
                    time.sleep(1+trial)
    assert tmp.stat().st_size == length
    tmp.replace(p)
    return p


def members(path, complete, process):
    with path.open("rb") as src,zstandard.ZstdDecompressor().stream_reader(src) as reader,tarfile.open(fileobj=reader,mode="r|") as tf:
        try:
            for it in tf:
                if it.isfile():
                    process(Path(it.name).name, it.size, tf, it)
        except (tarfile.ReadError,zstandard.ZstdError,EOFError):
            if complete:raise


def parse(split, paths, excluded_days):
    meta, radar, focus = {}, {}, {}
    def read_meta(name,size,tf,item):
        if not name.endswith(".xml"):return
        doc=ET.parse(tf.extractfile(item))
        ident=doc.findtext("Scene_Info/Scene_ID")
        event,key=ident.split("_")[-2:]
        assert name==ident+".xml" and key not in meta
        meta[key]=(event,doc.findtext("SARData/SARProduct"),doc.findtext("SARData/SLCSwath"),
                   doc.findtext("ProcessingData/StatisticsReport/SeaArea/Scenario"))
    members(paths["labels"],True,read_meta)
    def read_rd(name,size,tf,item):
        if "-vh-" not in name.lower() or not name.endswith(".npy"):return
        m=re.fullmatch(r"(s1[ab])-iw-raw-s-vh-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d+)-([a-f\d]+)-iw(\d)-fd_(\d+)_rescaled\.npy",name.lower())
        assert m
        sat,t0,t1,orbit,dtag,sw,key=m.groups()
        assert key not in radar and key in meta
        event,prod,swath,scene=meta[key]
        id_tokens=prod.lower().split("_")
        assert sat==id_tokens[0] and orbit==id_tokens[7] and dtag==id_tokens[8] and sw==swath
        date=lambda t:datetime.strptime(t,"%Y%m%dt%H%M%S")
        assert max(date(t0),date(id_tokens[5]))<min(date(t1),date(id_tokens[6]))
        assert t0[:8]==id_tokens[5][:8] and t0[:8] not in excluded_days
        mat=np.load(io.BytesIO(tf.extractfile(item).read()),allow_pickle=False)
        assert mat.dtype==np.complex64 and mat.ndim==2 and mat.shape[1]==512 and np.isfinite(mat).all()
        power=np.count_nonzero(mat)
        view=rd_view(mat)[0] if power else None
        radar[key]=(view,t0[:8],sw,scene,power/mat.size)
    members(paths["range_compressed_rescaled"],False,read_rd)
    def read_slc(name,size,tf,item):
        m=re.fullmatch(r"DB_OPENSAR_FD_(\d+)_(\d+)_SLC_VH\.tiff",name)
        if not m:return
        event,key=m.groups()
        if key not in radar:return
        assert key not in focus and event==meta[key][0]
        raw=tifffile.imread(io.BytesIO(tf.extractfile(item).read()))
        assert raw.shape in ((512,512),(513,513)) and raw.dtype==np.complex64 and np.isfinite(raw).all()
        views={}
        for name,r,c in (("tl",0,0),("tr",0,-512),("bl",-512,0),("br",-512,-512)):
            if raw.shape==(512,512) and name!="tl":
                views[name]=views["tl"]
            else:
                views[name]=source_image(raw[r:r+512 if r==0 else None,c:c+512 if c==0 else None])[0]
        focus[key]=views, float(np.count_nonzero(raw)/raw.size), raw.shape[0]
    members(paths["patches"],paths["patches"].stat().st_size==SIZES[split]["patches"],read_slc)
    keys=sorted(k for k in focus if all(v is not None for v in focus[k][0].values()) and radar[k][0] is not None)
    refs=[radar[k] for k in keys]
    def counts(z):return dict(Counter(z))
    return keys,{"focus":np.stack([focus[k][0]["tl"] for k in keys]),
        **{"focus_"+pos:np.stack([focus[k][0][pos] for k in keys]) for pos in ("tr","bl","br")},
        "slc_size":np.asarray([focus[k][2] for k in keys]),"rd":np.stack([radar[k][0] for k in keys]),
        "day":np.asarray([v[1] for v in refs]),"swath":np.asarray([v[2] for v in refs]),"key":np.asarray(keys),
        "product":np.asarray([meta[k][1] for k in keys])},dict(
        xml=len(meta),complete_vh_rd_members=len(radar),matched_focused_vh=len(focus),admitted=len(keys),
        joint_nonzero_energy_losses=len(focus)-len(keys),days=counts(v[1] for v in refs),scene=counts(str(v[3]) for v in refs),
        days_and_slc_shape=counts(radar[k][1]+"_"+str(focus[k][2]) for k in keys),
        rd_nonzero_fraction_range=[float(min(v[4] for v in refs)),float(max(v[4] for v in refs))],
        focused_nonzero_fraction_range=[min(focus[k][1] for k in keys),max(focus[k][1] for k in keys)],
        swath_and_day=counts(v[1]+"_IW"+v[2] for v in refs))


def checksum(path):
    digest=hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda:src.read(4*MIB),b""):
            digest.update(block)
    return digest.hexdigest()


def main(data):
    cache=data/HERE.name
    cache.mkdir(parents=True,exist_ok=True)
    project=Path(os.environ["SAR_RD_RESEARCH_ROOT"])
    registry=json.loads((project/"teacher_split_audit/overlap.json").read_bytes())["scenes"]
    published={r["slc_product"] for r in registry.values() if r["published_rd_split"]}
    assert len(published)==15
    excluded={p.split("_")[5][:8] for p in published}
    jobs=[(cache,s,k,SIZES[s][k] if k=="labels" else 128*MIB) for s in SIZES for k in SIZES[s]]
    with ThreadPoolExecutor(6) as pool:paths=list(pool.map(download,jobs))
    output={}
    for s in SIZES:
        selected={job[2]:p for job,p in zip(jobs,paths) if job[1]==s}
        keys,arrays,row=parse(s,selected,excluded)
        counts=row["days"]
        if not counts or min(counts.values())<12:
            selected["patches"]=download((cache,s,"patches",320*MIB))
            keys,arrays,row=parse(s,selected,excluded)
        np.savez_compressed(cache/f"{s}_admitted.npz",**arrays)
        row["archive_prefix_bytes"]={k:v.stat().st_size for k,v in selected.items()}
        row["archive_prefix_sha256"]={k:checksum(v) for k,v in selected.items()}
        output[s]=row
    write(HERE/"admission.json",dict(source_commit=REV,split=output,sea_detection_scored=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    main(parser.parse_args().data)
