"""Construct half-chip seam views on a shared SLC grid. Only July development acquisitions are eligible."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from rc_geolocation import ChipGeometry

DAYS={"20200706":"calibration","20200719":"target"}
WIDTH=64
LIM=512


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def paths(day):
    if day not in DAYS:
        raise ValueError("Unregistered acquisition")
    return (ROOT/"third_development_footprint/additional"/day/"private",
            ROOT/"third_development_signal/additional"/day/"private", HERE/"private"/day)


def gridmeta(day):
    evidence,signal,_=paths(day)
    source=read(evidence/"selection.json")
    native=signal/"native"
    acquisitions={p.stem.split("_")[-2]:p for p in native.glob("*-vh-*_rescaled.npy")}
    if set(acquisitions)!=set(source["chart_ids"]):
        raise ValueError("Incomplete native inputs")
    positions={}
    geos={}
    for k in sorted(acquisitions):
        m=ET.parse(native/("DB_OPENSAR_VD_"+k+".xml")).getroot()
        if m.findtext("SARData/SARProduct")!=source["product"] or m.find(".//List_of_ships") is not None:
            raise ValueError("Metadata must contain no object list")
        rc=np.load(acquisitions[k],mmap_mode="r",allow_pickle=False)
        g=ChipGeometry.from_metadata(m,ROOT/"engineering_local/safe_annotations",rc.shape)
        c=m.find("ProcessingData/Corner_Coord")
        y=int(float(c.findtext("SARData_Line").split()[0]))-1
        b,y=divmod(y,len(g.first_valid))
        x=g.first_sample-1
        key=(int(m.findtext("SARData/SLCSwath")),b,y//512,x//512)
        if x%512 or y%512 or key in positions:
            raise ValueError("Nonadjacent origin convention")
        positions[key]=k
        geos[k]=g
    return positions,geos


def valid_field(image,g):
    row,col=np.ogrid[:512,:512]
    return (image>0)&g.valid(g.pulse(row),col)


def view_sides(a,b,axis):
    if axis=="col":
        return a[:,256:],b[:,:256]
    return a[256:,:],b[:256,:]


def strips(parts,axis):
    a,b=parts
    if axis=="col":
        return a[:,-16:],b[:,:16]
    return a[-16:,:],b[:16,:]


def prepare(day):
    _,signal,private=paths(day)
    positions,geos=gridmeta(day)
    pairs=[]
    counts=Counter()
    deltas={"col":[],"row":[]}
    images={}
    valid={}
    (private/"views").mkdir(parents=True,exist_ok=True)
    for (s,b,i,j),k in sorted(positions.items()):
        for axis,nb in (("col",(s,b,i,j+1)),("row",(s,b,i+1,j))):
            other=positions.get(nb)
            if other is None:
                continue
            counts[axis+"_geometric"]+=1
            for key in (k,other):
                if key not in images:
                    a=np.load(signal/"images"/(key+".npy"),allow_pickle=False,mmap_mode="r")
                    if a.shape!=(512,512) or not np.isrealobj(a) or not np.isfinite(a).all() or (a<0).any():
                        raise ValueError("Unexpected VH projection")
                    images[key]=a
                    valid[key]=valid_field(a,geos[key])
            imgs=view_sides(images[k],images[other],axis)
            masks=view_sides(valid[k],valid[other],axis)
            if min(a.mean() for a in masks)<.75:
                counts[axis+"_half_support_reject"]+=1
                continue
            narrow=strips(masks,axis)
            if min(a.mean() for a in narrow)<.75:
                counts[axis+"_strip_support_reject"]+=1
                continue
            med=[float(np.median(a[mask])) for a,mask in zip(strips(imgs,axis),narrow)]
            db=20*np.log10(med[1]/med[0])
            deltas[axis].append(db)
            if abs(db)>6:
                counts[axis+"_radiometry_reject"]+=1
                continue
            counts[axis+"_admitted"]+=1
            pair_id=str(len(pairs)+1)
            pairs.append(dict(id=pair_id,a=k,b=other,axis=axis))
            img=np.concatenate(imgs,axis=1 if axis=="col" else 0)
            np.save(private/"views"/(pair_id+".npy"),img,allow_pickle=False)
    save(private/"pairs.json",pairs)
    stats={k:dict(count=len(v),signed_min_median_max_dB=np.percentile(v,[0,50,100]).tolist(),
                  median_abs_dB=float(np.median(np.abs(v)))) if v else None for k,v in deltas.items()}
    save(HERE/(day+"_geometry.json"),dict(original_charts=len(positions),pair_counts=dict(counts),
        measured_strip_contrast_amplitude_ratio=stats,accepted_views=len(pairs),view_shape=[512,512]))
    print(day,dict(counts),flush=True)


def owner(x,y,pair):
    across,along=(x,y) if pair["axis"]=="col" else (y,x)
    if not (256-WIDTH<=across<256+WIDTH and WIDTH<=along<LIM-WIDTH):
        return None
    side="a" if across<256 else "b"
    shift=256 if side=="a" else -256
    dx,dy=(shift,0) if pair["axis"]=="col" else (0,shift)
    return pair[side],dx,dy


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",choices=DAYS)
    day=p.parse_args().day
    if day=="20200719" and not (HERE/"july06_thresholds.json").is_file():
        p.error("July 6 cutoffs must be recorded before July 19 processing")
    prepare(day)
