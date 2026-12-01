"""Extract only the registered VV measurements from the public training release; check and project each."""
import argparse
import io
import json
from pathlib import Path
import re
import sys
import tarfile
from xml.etree import ElementTree as ET
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
LOCAL=OUT/"private"
DATES=("20200724","20200824","20200910")
CONTROL="20200706"
sys.path.insert(0,str(ROOT))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value, compact=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=None if compact else 2,allow_nan=False)+"\n",encoding="utf8")


def manifest(date):
    if date==CONTROL:
        geom=ROOT/"third_development_footprint/additional"/date/"private"
        signal=ROOT/"third_development_signal/additional"/date/"private"
    else:
        geom=signal=ROOT/"later_acquisitions"/date/"private"
    roster=read(geom/"selection.json")
    ids=set(roster["chart_ids"])
    native=signal/"native"
    shapes=read(signal/"native_shapes.json")
    paths={re.search(r"VD_(\d+)_rescaled",p.name)[1]:p for p in native.glob("*-vh-*-VD_*_rescaled.npy")}
    if ids!=set(paths) or ids!=set(shapes):
        raise ValueError("Unexpected VH archive membership")
    if date==CONTROL:
        prior=ROOT/"early_dual_inputs/private/extra"/date/"vv"
        ids={next(k for k in sorted(ids,key=int) if np.load(prior/(k+".npy"),mmap_mode="r").any())}
    if roster["product"].split("_")[5][:8]!=date:
        raise ValueError("Unexpected date")
    return roster["product"], {k:(native/("DB_OPENSAR_VD_"+k+".xml"),shapes[k],paths[k].name.replace("-s-vh-","-s-vv-")) for k in ids}


def extract():
    from scan_publisher_nonship import Snapshot
    import zstandard
    expected={}
    for date in (CONTROL,*DATES):
        scene,rows=manifest(date)
        for key,(xml,shape,name) in rows.items():
            if key in expected or ET.parse(xml).findtext("SARData/SARProduct")!=scene:
                raise ValueError("Ambiguous observation")
            expected[key]=(date,shape,name)
    if len(expected)!=868:
        raise ValueError("Cohort membership has changed")
    arc=Snapshot(ROOT/"intake_local/range_cache/train/range_compressed_rescaled")
    if arc.limit!=arc.total:
        raise ValueError("Incomplete public training archive")
    found=set()
    with zstandard.ZstdDecompressor().stream_reader(arc,closefd=False) as stream:
        with tarfile.open(fileobj=stream,mode="r|",bufsize=2**20) as tar:
            for member in tar:
                name=Path(member.name).name
                hit=re.fullmatch(r"s1[a-z]-iw-raw-s-vv-.*-VD_(\d+)_rescaled\.npy",name)
                if not hit or hit[1] not in expected or not member.isfile():
                    continue
                key=hit[1]
                date,shape,exp=expected[key]
                if name!=exp or key in found or not 0<member.size<16_000_000:
                    raise ValueError("VV observation identity or file size does not match VH")
                payload=tar.extractfile(member).read()
                z=np.load(io.BytesIO(payload),allow_pickle=False)
                if list(z.shape)!=shape or not np.iscomplexobj(z) or not np.isfinite(z).all() or z.shape[1]!=512:
                    raise ValueError("Unexpected raw VV")
                p=LOCAL/date/"native_vv"/(key+".npy")
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(payload)
                found.add(key)
    if found!=set(expected):
        raise ValueError("Missing VV source observation")
    save(OUT/"admission.json",dict(public_source="complete OpenSAR train range-compressed archive",
        vv_arrays_checked=len(found),checks=["paired native name","complex shape and finiteness","source product","complete roster"],
        count_by_date={d:sum(v[0]==d for v in expected.values()) for d in (CONTROL,*DATES)}))


def power_all():
    sys.path.insert(0,str(ROOT/"local_rd_input"))
    from frames import analyze
    for date in (CONTROL,*DATES):
        _,rows=manifest(date)
        dest=LOCAL/date/"power"
        dest.mkdir(parents=True,exist_ok=True)
        for k in rows:
            raw=np.load(LOCAL/date/"native_vv"/(k+".npy"),allow_pickle=False)
            spectrum,centers=analyze(raw)
            np.savez(dest/(k+".npz"),power=np.square(np.abs(spectrum)).astype(np.float32),centers=centers,count=len(raw))
        print(date,len(rows),"powers",flush=True)


def project_all():
    import torch
    sys.path.insert(0,str(ROOT/"power_rd_projection"))
    from project_power import project
    torch.set_num_threads(2)
    recipe=read(ROOT/"early_disjoint/calibrate/result.json")["selected"]
    safe=ROOT/"engineering_local/vv_safe"
    result={}
    for date in (CONTROL,*DATES):
        scene,rows=manifest(date)
        output=LOCAL/date/"vv"
        output.mkdir(parents=True,exist_ok=True)
        valid=0
        for k,(xml,shape,_) in rows.items():
            head=ET.parse(xml).getroot()
            beam=head.findtext("SARData/SLCSwath")
            if ET.parse(safe/scene/("IW"+beam+".xml")).findtext(".//adsHeader/polarisation")!="VV":
                raise ValueError("Incorrect SAFE polarization")
            with np.load(LOCAL/date/"power"/(k+".npz"),allow_pickle=False) as bundle:
                img=project(bundle["power"],bundle["centers"],int(bundle["count"]),head,safe,
                            recipe["sign"],recipe["migrate"],recipe["bandwidth"])
            if img.shape!=(512,512) or not np.isfinite(img).all() or img.min()<0:
                raise ValueError("Invalid projected VV")
            np.save(output/(k+".npy"),img,allow_pickle=False)
            valid+=int(img.any())
            if date==CONTROL:
                prior=np.load(ROOT/"early_dual_inputs/private/extra"/date/"vv"/(k+".npy"),allow_pickle=False)
                error=float(np.max(np.abs(prior-img)))
                if error!=0. or not img.any():
                    raise ValueError("Nonzero control failed")
        result[date]=dict(charts=len(rows),nonzero_vv=valid)
        if date==CONTROL:
            result[date]["nonzero_control_max_absolute_error"]=error
        print(date,len(rows),valid,flush=True)
    save(OUT/"projection.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("extract","power","project"))
    stage=p.parse_args().stage
    if stage=="extract":
        extract()
    elif stage=="power":
        power_all()
    else:
        project_all()
