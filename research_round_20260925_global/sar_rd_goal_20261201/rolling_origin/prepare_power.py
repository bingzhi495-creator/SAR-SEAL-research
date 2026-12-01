"""Collect the admitted training power projections; export absent ones from the complete identified training archive."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np

STUDY=Path(__file__).resolve().parents[1]
for p in (STUDY,STUDY/"local_rd_input",STUDY/"power_rd_projection"):
    sys.path.insert(0,str(p))
from third_development_signal.prepare import header


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def candidate_sources(study,rec,pol):
    k=rec["id"]+".npy"
    date=rec["scene"].split("_")[5][:8]
    yield study/"power_rd_dual/private"/("images_"+pol+"_train")/k
    if date in ("20200511","20200514"):
        if pol=="vv":
            yield study/"early_dual_inputs/private/extra"/date/"vv"/k
        else:
            sig=study/"third_development_signal"
            if date=="20200514":
                sig=sig/"additional"/date
            yield sig/"private/images"/k


def prepare(a):
    from frames import analyze
    from scan_publisher_nonship import Snapshot
    import zstandard
    rows=read(a.records)
    absent={}
    counts=Counter()
    for pol in ("vv","vh"):
        (a.out/("train_"+pol)).mkdir(parents=True,exist_ok=True)
        (a.out/("new_power_"+pol)).mkdir(parents=True,exist_ok=True)
    for r in rows:
        sources={p:next((f for f in candidate_sources(a.study,r,p) if f.is_file()),None) for p in ("vh","vv")}
        if all(sources.values()):
            for pol,src in sources.items():
                shutil.copyfile(src,a.out/("train_"+pol)/src.name)
            counts["reused_measured_pairs"]+=1
        else:
            s,clean=header(Path(r["xml"]))
            if s!=r["scene"]:
                raise ValueError("Missing source-chart acquisition")
            absent[r["id"]]=clean
    counts["fresh_pairs_required"]=len(absent)
    found={}
    snapshot=Snapshot(a.study/"intake_local/range_cache/train/range_compressed_rescaled")
    if snapshot.limit!=snapshot.total:
        raise ValueError("Incomplete source archive")
    with zstandard.ZstdDecompressor().stream_reader(snapshot,closefd=False) as rd:
        with tarfile.open(fileobj=rd,mode="r|",bufsize=2**20) as tar:
            for member in tar:
                name=Path(member.name).name
                m=re.fullmatch(r"s1[a-z]-iw-raw-s-(vh|vv)-.*-VD_(\d+)_rescaled\.npy",name)
                if not m or m[2] not in absent or not member.isfile():
                    continue
                pol,k=m[1],m[2]
                if (pol,k) in found or not 0<member.size<16_000_000:
                    raise ValueError("Unexpected duplicate or size")
                raw=np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False)
                if raw.shape[1]!=512 or raw.ndim!=2:
                    raise ValueError("Unexpected range grid")
                spec,centers=analyze(raw)
                found[pol,k]=(name.replace("-s-"+pol+"-","-s-pol-"),raw.shape)
                np.savez(a.out/("new_power_"+pol)/(k+".npz"),power=np.square(np.abs(spec)).astype(np.float32),
                         centers=centers,sample_count=len(raw),header=absent[k])
    if any(("vv",k) not in found or ("vh",k) not in found or found["vv",k]!=found["vh",k] for k in absent):
        raise ValueError("Native time, range or swath differs between polarization sources")
    a.summary.write_text(json.dumps(counts,indent=2)+"\n",encoding="utf8")
    print(dict(counts),flush=True)


def project_pol(a):
    import torch
    from project_power import project
    torch.set_num_threads(2)
    recipe=read(a.study/"early_disjoint/calibrate/result.json")["selected"]
    safe=a.study/"engineering_local"/("vv_safe" if a.pol=="vv" else "safe_annotations")
    checked=set()
    for path in (a.out/("new_power_"+a.pol)).glob("*.npz"):
        with np.load(path,allow_pickle=False) as bundle:
            if set(bundle.files)!={"power","centers","sample_count","header"}:
                raise ValueError("Unexpected local real-power fields")
            power,centers,count=bundle["power"],bundle["centers"],int(bundle["sample_count"].item())
            root=ET.fromstring(str(bundle["header"].item()))
        scene,sw=root.findtext("SARData/SARProduct"),root.findtext("SARData/SLCSwath")
        if (scene,sw) not in checked:
            if ET.parse(safe/scene/("IW"+sw+".xml")).findtext(".//adsHeader/polarisation")!=a.pol.upper():
                raise ValueError("Wrong SAFE polarization")
            checked.add((scene,sw))
        image=project(power,centers,count,root,safe,recipe["sign"],recipe["migrate"],recipe["bandwidth"])
        np.save(a.out/("train_"+a.pol)/(path.stem+".npy"),image,allow_pickle=False)
    admission={r["id"] for r in read(a.records)}
    if {f.stem for f in (a.out/("train_"+a.pol)).glob("*.npy")}!=admission:
        raise ValueError("Training projection keys differ from frozen roster")
    print("Complete training channel",a.pol,len(admission),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","project"))
    p.add_argument("--pol",choices=("vh","vv"))
    for k in ("study","records","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--summary",type=Path)
    args=p.parse_args()
    (prepare if args.stage=="prepare" else project_pol)(args)
