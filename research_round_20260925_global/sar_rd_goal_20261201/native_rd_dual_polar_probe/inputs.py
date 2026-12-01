"""Read paired VV/VH from the two complete original public training archives."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import os
import re
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
import zstandard

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent))
sys.path[:0] = [str(HERE.parent/"native_rd_focus_transfer"), str(HERE.parent/"native_rd_crop_classification"),
                str(ROOT), str(ROOT/"tools_local")]
from focus_inputs import DAYS, put, read, source_image
from prepare import rd_view
from focused_ceiling.extract import Parts
from rc_geolocation import ChipGeometry
from scan_publisher_nonship import Snapshot


def main(data):
    out = data/HERE.name
    out.mkdir(parents=True, exist_ok=True)
    with np.load(data/"native_rd_focus_transfer/paired.npz") as old:
        old = {k: old[k] for k in old.files}
    key, day, y = old["key"], old["day"], old["y"]
    assert len(key)==531 and len(set(key))==531
    roster = read(ROOT/"intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    native_shapes = {str(r["patch"]): tuple(r["native_shape"]) for r in
                     read(ROOT/"chart_detection/charts_private/train/index_private.json")}
    idx = {k:i for i,k in enumerate(key)}
    centres = {}
    geometries = {}
    for k,i in idx.items():
        xml = ET.parse(ROOT/"intake_local/full_labels/train"/f"DB_OPENSAR_VD_{k}.xml").getroot()
        parent = xml.findtext("SARData/SARProduct")
        assert parent==roster[k] and parent.split("_")[5][:8]==day[i]
        obj, = xml.findall(".//List_of_ships/Ship")
        c = obj.find("Centroid_Position")
        assert float(c.findtext("Latitude"))==old["lat"][i] and float(c.findtext("Longitude"))==old["lon"][i]
        row, col = (float(c.findtext(t))-1 for t in ("Scene_Line","Scene_Sample"))
        geom = ChipGeometry.from_metadata(xml,ROOT/"engineering_local/safe_annotations",native_shapes[k])
        pulse = float(geom.pulse(row))
        assert geom.valid(pulse,col)
        centres[k] = (round(row),round(col),round(pulse))
        geometries[k] = (parent,xml.findtext("SARData/SLCSwath"))
    arrays = {domain: {pol: {} for pol in ("vv","vh")} for domain in ("focused","rd")}
    errors = defaultdict(float)
    counts = defaultdict(Counter)
    seen = set()
    fdir = ROOT/"slc_local/range_cache/train/patches"
    parts = sorted(fdir.glob("*.bin"))
    assert sum(f.stat().st_size for f in parts)==int((fdir/"length.txt").read_text())==3709705662
    pat = re.compile(r"DB_OPENSAR_VD_(\d+)_SLC_(VV|VH)\.tiff",re.I)
    with zstandard.ZstdDecompressor().stream_reader(Parts(parts),closefd=False) as stream, tarfile.open(fileobj=stream,mode="r|") as tf:
        for member in tf:
            hit = pat.fullmatch(Path(member.name).name)
            if hit is None or hit[1] not in idx:continue
            k, pol = hit[1],hit[2].lower()
            token = ("focused",k,pol)
            assert member.isfile() and token not in seen and member.size<4000000
            seen.add(token)
            raw = tifffile.imread(BytesIO(tf.extractfile(member).read()))
            assert raw.dtype==np.complex64
            view,power = source_image(raw)
            r,c,_ = centres[k]
            if view is None or not power[max(0,r-1):r+2,max(0,c-1):c+2].any():continue
            arrays["focused"][pol][k] = view
            counts[day[idx[k]]]["focus_"+pol+"_nonzero_exact_center"]+=int(power[r,c]>0)
            if pol=="vh":
                e = float(np.abs(view-old["focused"][idx[k]]).max())
                assert e<1.e-6
                errors["focused_vh_repeat"]=max(errors["focused_vh_repeat"],e)
    print("Published focus members",len(seen),flush=True)
    arc = Snapshot(ROOT/"intake_local/range_cache/train/range_compressed_rescaled")
    assert arc.limit==arc.total==10395354466
    pat = re.compile(r"(s1[ab])-iw-raw-s-(vv|vh)-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d+)-([0-9a-f]+)-iw([123])-VD_(\d+)_rescaled\.npy",re.I)
    raw_names = {}
    with zstandard.ZstdDecompressor().stream_reader(arc,closefd=False) as stream, tarfile.open(fileobj=stream,mode="r|") as tf:
        for member in tf:
            hit = pat.fullmatch(Path(member.name).name)
            if hit is None or hit[8] not in idx:continue
            k,pol = hit[8],hit[2].lower()
            token = ("rd",k,pol)
            assert member.isfile() and token not in seen and member.size<16000000
            seen.add(token)
            parent,swath = geometries[k]
            mission,_,_,_,_,t0,t1,orbit,take,_ = parent.lower().split("_")
            assert (hit[1].lower(),hit[5],hit[6].lower(),hit[7])==(mission,orbit,take,swath)
            assert hit[3][:8]==day[idx[k]] and max(hit[3].lower(),t0)<min(hit[4].lower(),t1)
            raw_names[k,pol] = hit[3].lower(),hit[4].lower()
            raw = np.load(BytesIO(tf.extractfile(member).read()),allow_pickle=False)
            assert raw.shape==native_shapes[k] and raw.dtype==np.complex64
            _,c,t=centres[k]
            center = raw[max(0,t-1):t+2,max(0,c-1):c+2]
            if not (np.isfinite(raw).all() and np.any(center)):continue
            out_view = rd_view(raw)
            if out_view is None:continue
            view,_,err,dft_err = out_view
            errors["max_parseval_"+pol]=max(errors["max_parseval_"+pol],err)
            errors["max_direct_dft_"+pol]=max(errors["max_direct_dft_"+pol],dft_err)
            arrays["rd"][pol][k]=view
            if pol=="vh":
                e=float(np.abs(view-old["rd"][idx[k]]).max())
                assert e<1.e-6
                errors["rd_vh_repeat"]=max(errors["rd_vh_repeat"],e)
    for k in key:
        if (k,"vv") in raw_names and (k,"vh") in raw_names:assert raw_names[k,"vv"]==raw_names[k,"vh"]
    keep=np.ones(len(key),dtype=bool)
    for domain,by_pol in arrays.items():
        for pol,rows in by_pol.items():
            for i,k in enumerate(key):
                counts[day[i]][domain+"_"+pol+"_named_member"] += int((domain,k,pol) in seen)
                counts[day[i]][domain+"_"+pol+"_with_signal_and_center"] += int(k in rows)
            keep &= np.isin(key,list(rows))
    def pack(domain):
        return np.stack([np.stack([arrays[domain][p][k] for p in ("vv","vh")]) for k in key[keep]])
    for d in DAYS:
        counts[d]["common_ship"]=int(((day==d)&(y==1)&keep).sum())
        counts[d]["common_nonship"]=int(((day==d)&(y==0)&keep).sum())
    np.savez_compressed(out/"inputs.npz",focused=pack("focused"),rd=pack("rd"),mask=keep)
    put(HERE/"admission.json",dict(original_items=len(key),common_items=int(keep.sum()),dates=counts,errors=errors,
        focus_archive_bytes=3709705662,range_compressed_archive_bytes=arc.total,
        parent_checks="unique numbered pair, original XML source, matching SLC/RAW mission, shared orbit and data-take, intersecting source times and swath; exact opposite-polarization raw timestamps",
        center_checks="original SAFE VH geometry physical coordinates, common author dimensions for both polarizations, nonzero finite 3x3 local support in both polarizations and both domains"))
    print("Common fully measured items",keep.sum(),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)

