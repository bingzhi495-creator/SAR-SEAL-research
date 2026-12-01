"""Independently export and project paired real VV power for the four predeclared development acquisitions."""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import re
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np

STUDY=Path(__file__).resolve().parents[1]
for path in (STUDY, STUDY/"local_rd_input", STUDY/"power_rd_projection"):
    sys.path.insert(0,str(path))
DATES=("20200511","20200514","20200706","20200719")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def membership(study):
    rows = {}
    for date in DATES:
        signal = study / "third_development_signal"
        geom = study / "third_development_footprint"
        if date != DATES[0]:
            signal, geom = signal / "additional" / date, geom / "additional" / date
        selection = read(geom / "private/selection.json")
        if selection["product"].split("_")[5][:8] != date:
            raise ValueError("Unexpected date in selection")
        ids = set(map(str,selection["chart_ids"]))
        native = signal/"private/native"
        shapes = read(signal/"private/native_shapes.json")
        paths = {re.search(r"VD_(\d+)_rescaled",p.name)[1]:p for p in native.glob("*-vh-*-VD_*_rescaled.npy")}
        if set(shapes)!=ids or set(paths)!=ids or set(rows)&ids:
            raise ValueError("Mismatched VH source charts")
        for k in ids:
            h = native/("DB_OPENSAR_VD_"+k+".xml")
            rows[k] = (date, selection["product"], h, shapes[k], paths[k].name.replace("-s-vh-","-s-vv-"))
    if len(rows)!=991:
        raise ValueError("Expected all preselected charts")
    return rows


def export(study, out):
    from frames import analyze
    from scan_publisher_nonship import Snapshot
    import zstandard
    rows = membership(study)
    snapshot = Snapshot(study / "intake_local/range_cache/train/range_compressed_rescaled")
    if snapshot.limit!=snapshot.total:
        raise ValueError("Incomplete public training archive")
    found = set()
    dates = defaultdict(int)
    for date in DATES:
        (out/date/"power").mkdir(parents=True,exist_ok=True)
    with zstandard.ZstdDecompressor().stream_reader(snapshot,closefd=False) as rd:
        with tarfile.open(fileobj=rd,mode="r|",bufsize=2**20) as tar:
            for member in tar:
                name = Path(member.name).name
                m = re.fullmatch(r"s1[a-z]-iw-raw-s-vv-.*-VD_(\d+)_rescaled\.npy",name)
                if not m or m[1] not in rows or not member.isfile():
                    continue
                key = m[1]
                date, product, header, expected_shape, expected_name = rows[key]
                if key in found or name!=expected_name:
                    raise ValueError("Acquisition/pulse interval/swath/ID mismatch for VV source "+name)
                if not 0<member.size<16_000_000:
                    raise ValueError("Invalid VV array size")
                raw = np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False)
                if list(raw.shape)!=expected_shape or raw.shape[1]!=512 or not np.iscomplexobj(raw) or not np.isfinite(raw).all():
                    raise ValueError("Different native geometry or invalid source")
                spec, centers = analyze(raw)
                clean = header.read_text(encoding="utf8")
                if ET.fromstring(clean).findtext("SARData/SARProduct")!=product:
                    raise ValueError("Cross-product pairing")
                np.savez(out/date/"power"/(key+".npz"), power=np.square(np.abs(spec)).astype(np.float32),
                         centers=centers, sample_count=len(raw), header=clean)
                found.add(key)
                dates[date] += 1
    if found!=set(rows):
        raise ValueError("Incomplete requested VV archive")
    print("VV pairs verified",dict(dates),flush=True)


def project_date(study,out,date):
    import torch
    from project_power import project
    torch.set_num_threads(2)
    selection = read(study/"early_disjoint/calibrate/result.json")["selected"]
    # The projection process accepts the stored real power and clean acquisition header only.
    manifest = study/"third_development_footprint"
    if date != DATES[0]:
        manifest = manifest/"additional"/date
    admitted = read(manifest/"private/selection.json")
    paths = sorted((out/date/"power").glob("*.npz"))
    if {p.stem for p in paths} != set(map(str,admitted["chart_ids"])):
        raise ValueError("Incomplete real VV powers")
    coord = study/"engineering_local/vv_safe"
    checked = set()
    (out/date/"vv").mkdir(parents=True,exist_ok=True)
    for p in paths:
        with np.load(p,allow_pickle=False) as bundle:
            if set(bundle.files)!={"power","centers","sample_count","header"}:
                raise ValueError("Unexpected fields in real power input")
            intensity,centers,count = bundle["power"],bundle["centers"],int(bundle["sample_count"].item())
            header = ET.fromstring(str(bundle["header"].item()))
        scene = header.findtext("SARData/SARProduct")
        beam = header.findtext("SARData/SLCSwath")
        if scene!=admitted["product"]:
            raise ValueError("Wrong projected acquisition")
        if beam not in checked:
            if ET.parse(coord/scene/("IW"+beam+".xml")).findtext(".//adsHeader/polarisation")!="VV":
                raise ValueError("Need channel-specific VV SAFE annotation")
            checked.add(beam)
        image = project(intensity,centers,count,header,coord,selection["sign"],selection["migrate"],selection["bandwidth"])
        np.save(out/date/"vv"/(p.stem+".npy"),image,allow_pickle=False)
    print("VV native power-only projection",date,len(paths),len(checked),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("export","project"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--date",choices=DATES)
    a=p.parse_args()
    if a.stage=="export":
        export(a.study,a.out)
    else:
        project_date(a.study,a.out,a.date)
