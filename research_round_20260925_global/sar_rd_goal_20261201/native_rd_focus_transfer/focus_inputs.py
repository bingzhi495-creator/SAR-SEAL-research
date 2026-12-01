"""Pair full published focused VH SLC members with the admitted full-aperture RD crops."""
import argparse
import io
import json
import os
from collections import Counter,defaultdict
from pathlib import Path
import sys
import tarfile
from xml.etree import ElementTree as ET
import numpy as np
import tifffile
import zstandard

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
NATIVE=HERE.parent/"native_rd_crop_classification"
TRAIN=("20200407","20200421","20200511","20200514","20200630")
CAL=("20200706","20200719")
TEST=("20200724","20200824","20200910")
DAYS=TRAIN+CAL+TEST

def read(path):return json.loads(path.read_text(encoding="utf-8-sig"))
def put(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")

def source_image(raw,amp=False):
    if raw.shape!=(512,512) or not np.isfinite(raw).all():raise ValueError("Incomplete published 512 x 512 window")
    if not amp and not np.iscomplexobj(raw):raise ValueError("Expected native focused complex values")
    if amp and (np.iscomplexobj(raw) or raw.min()<0):raise ValueError("Expected real nonnegative saved amplitude")
    power=(np.abs(raw.astype("c16"))**2 if not amp else raw.astype("f8")**2)
    if power.max()<=0:return None,power
    coarse=power.reshape(64,8,64,8).mean((1,3))
    standardized=(np.clip(10*np.log10(np.maximum(coarse/coarse.mean(),1.e-12)),-24,24)/24).astype("f4")
    return standardized,power

def old_image(day,key):
    if day in TRAIN:
        return ROOT/"slc_local/train"/f"DB_OPENSAR_VD_{key}_SLC_VH.tiff",False
    if day in CAL:
        return ROOT/"focused_ceiling/private"/day/"slc"/(key+".npy"),True
    if day in TEST:
        return ROOT/"later_paired_focus/private"/day/(key+".npy"),True
    raise ValueError("unexpected date")

def run(data):
    archive_dir=ROOT/"slc_local/range_cache/train/patches"
    sys.path.insert(0,str(ROOT))
    from focused_ceiling.extract import Parts
    cache=data/HERE.name
    cache.mkdir(parents=True,exist_ok=True)
    with np.load(data/NATIVE.name/"derived/cohort.npz") as table:
        key=table["key"].astype(str);day=table["day"].astype(str);y=table["y"].astype(int)
        lat,lon=table["lat"],table["lon"];rd=table["x"]
    assert set(day)==set(DAYS) and len(set(key))==len(key) and rd.shape==(len(y),64,64)
    assert np.isfinite(rd).all() and np.abs(rd).max()<=1
    names={f"DB_OPENSAR_VD_{k}_SLC_VH.tiff":i for i,k in enumerate(key)}
    values=[None]*len(key);meta=defaultdict(Counter);centres={}
    prior=read(ROOT/"engineering_local/train_val_event_map.json")["events_by_product"]
    duplicate_guard=set()
    for i,k in enumerate(key):
        xml=ET.parse(ROOT/"intake_local/full_labels/train"/f"DB_OPENSAR_VD_{k}.xml")
        prod=xml.findtext("SARData/SARProduct")
        assert prod.split("_")[5][:8]==day[i]
        obj,=xml.findall(".//List_of_ships/Ship")
        c=obj.find("Centroid_Position")
        la,lo=float(c.findtext("Latitude")),float(c.findtext("Longitude"))
        assert la==lat[i] and lo==lon[i]
        ref=prior[prod][f"{la:.7f},{lo:.7f}"]
        assert ref["is_vessel"] is not None and int(ref["is_vessel"])==y[i] and ref["confidence"] in ("HIGH","MEDIUM")
        event=(day[i],ref["detect_id"])
        assert event not in duplicate_guard
        duplicate_guard.add(event)
        row=int(np.rint(float(c.findtext("Scene_Line"))-1))
        col=int(np.rint(float(c.findtext("Scene_Sample"))-1))
        assert 0<=row<512 and 0<=col<512
        centres[i]=(row,col)
    parts=sorted(archive_dir.glob("*.bin"))
    assert sum(f.stat().st_size for f in parts)==int((archive_dir/"length.txt").read_text())==3709705662
    stream=Parts(parts)
    seen=set(); prior_error=0.; direct_error=0.
    with zstandard.ZstdDecompressor().stream_reader(stream,closefd=False) as ds, tarfile.open(fileobj=ds,mode="r|") as tf:
        for item in tf:
            name=Path(item.name).name
            if name not in names:continue
            i=names[name]
            assert item.isfile() and i not in seen and item.size<4_000_000
            raw=tifffile.imread(io.BytesIO(tf.extractfile(item).read()))
            v,power=source_image(raw)
            seen.add(i)
            m=meta[day[i]]
            m["matched_published_original"]+=1
            m[str(raw.dtype)]+=1
            if v is not None:
                r,c=centres[i]
                pixel=power[r,c]
                area=power[max(0,r-1):r+2,max(0,c-1):c+2]
                m["positive_focused_reference_neighbourhood"]+=int(area.max()>0)
                m["positive_focused_exact_reference_cell"]+=int(pixel>0)
                m["fully_nonzero_focused_member"]+=int((power>0).all())
                # Match physical input to the earlier cached intensity when one is available.
                old,isamp=old_image(day[i],key[i])
                if old.is_file():
                    other=np.load(old,allow_pickle=False) if isamp else tifffile.imread(old)
                    prev,_=source_image(other,isamp)
                    err=float(np.max(abs(prev-v)))
                    assert err<2e-5
                    prior_error=max(prior_error,err);m["earlier_local_copy_checked"]+=1
                for rr,cc in ((0,0),(31,31),(63,63)):
                    scalar=power[8*rr:8*rr+8,8*cc:8*cc+8].sum()/64
                    expect=np.clip(10*np.log10(max(1.e-12,scalar/power.mean())),-24,24)/24
                    direct_error=max(direct_error,abs(expect-float(v[rr,cc])))
                values[i]=v
                m["paired_ship" if y[i] else "paired_nonship"]+=1
    assert len(seen)==len(key) and direct_error<1e-6
    keep=np.asarray([s is not None for s in values])
    arr=np.stack([v for v in values if v is not None])
    for d in DAYS:
        meta[d]["rd_eligible"]+=int((day==d).sum())
        meta[d]["all_zero_focus_excluded"]+=int(((day==d)&~keep).sum())
    np.savez_compressed(cache/"paired.npz",key=key[keep],day=day[keep],y=y[keep],focused=arr,rd=rd[keep],lat=lat[keep],lon=lon[keep])
    put(HERE/"admission.json",dict(dates=meta,source_paired_unique_rows=int(keep.sum()),rd_eligible=len(keep),
        source_relative_db_cache_max_difference=prior_error,independent_scalar_binning_max_error=direct_error,
        dataset="OpenSAR Insight official training split",direct_original_archive_compressed_bytes=3709705662,
        focused_shape=[512,512],focused_input_shape=[64,64],rd_input_shape=[64,64],
        deduplicated_same_day_event_ids_and_physical_center_in_original_pair=True))
    print("Matched published VH members",int(keep.sum()),"/",len(keep),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);run(p.parse_args().data)

