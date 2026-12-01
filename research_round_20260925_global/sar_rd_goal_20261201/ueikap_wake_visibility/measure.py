"""Area-weighted signed power contrasts on a common, historical measured sea grid."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import struct
import sys
import zipfile
import zlib

import numpy as np
from scipy import ndimage
import shapely
from shapely.geometry import box, Point, Polygon
from shapely.ops import transform, unary_union
import tifffile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"channel_independent_sources"),str(ROOT/"tools_local"),str(ROOT/"denmark_rd_blind_search")]
from wakes import SELECTED,make_key,TO
from search import ring_sum


def json_file(p):
    return json.loads(p.read_bytes())


def chips_from_archive(cache):
    # Only use already-cached publisher members, validating their cleartext size and ZIP CRC.
    central=(cache/"UEIKAP_SAR.central").read_bytes()
    n=central.count(b"PK\x01\x02")
    end=struct.pack("<4s4H2IH",b"PK\x05\x06",0,0,n,n,len(central),0,0)
    groups=defaultdict(dict)
    with zipfile.ZipFile(BytesIO(central+end)) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or entry.filename.startswith("__MACOSX/") or not any(t in entry.filename for t in SELECTED):
                continue
            kind=next((s for s in ("images_tifs","labels_jsons","AIS_interpolated_SAR_UEIKAP")
                       if "/"+s+"/" in entry.filename),None)
            if kind:
                groups[make_key(entry.filename)][kind]=entry
    def member(entry):
        suffix=sha256(entry.filename.encode()).hexdigest()[:24]
        data=(cache/f"UEIKAP_SAR_{suffix}.member").read_bytes()
        assert len(data)==entry.file_size and zlib.crc32(data)==entry.CRC
        return data
    chips=[]
    for entries in groups.values():
        with tifffile.TiffFile(BytesIO(member(entries["images_tifs"]))) as tif:
            p=tif.pages[0]
            geo=p.tags[34735].value
            keys=[geo[j:j+4] for j in range(4,len(geo),4)]
            assert p.shape==(512,512,3) and (2048,0,1,4326) in keys and (1025,0,1,1) in keys
            xstep,ystep,_=p.tags[33550].value
            c,r,_,x0,y0,_=p.tags[33922].value
            assert r==c==0
        frame=transform(TO,shapely.segmentize(box(x0,y0-512*ystep,x0+512*xstep,y0),.002))
        annotation=json.loads(member(entries["labels_jsons"]))
        assert [v["name"] for v in annotation["categories"]]==["wake"]
        polygons=[]
        for item in annotation["annotations"]:
            assert item["category_id"]==annotation["categories"][0]["id"]
            for ring in item["segmentation"]:
                c,r=np.array(ring).reshape(-1,2).T
                poly=shapely.make_valid(Polygon(np.c_[x0+xstep*c,y0-ystep*r]))
                polygons.append(transform(TO,shapely.segmentize(poly,.001)))
        chips.append(dict(frame=frame,wake=unary_union(polygons),polygons=len(polygons),
                          point_entry=entries["AIS_interpolated_SAR_UEIKAP"],observations=[]))
    def single_point(chip):
        row,=csv.DictReader(StringIO(member(chip["point_entry"]).decode("utf-8-sig")))
        return Point(TO(float(row["Longitude"]),float(row["Latitude"])))
    assert len(chips)==20 and sum(v["polygons"] for v in chips)==21
    return chips,single_point


def load_observations(chips):
    origin=ROOT/"denmark_iw3_repeat"
    count=0
    for g in range(7,35,3):
        conf=json_file(origin/f"blind_{g}_120.json")
        assert conf["group"]==g and not conf["used_ais"]
        for part in sorted(conf["parts"],key=lambda p:p["suffix"]):
            count+=1
            with np.load(origin/"private"/str(g)/("sea_"+part["suffix"]+".npz"),allow_pickle=False) as z:
                mask=z["mask"]
                xy=np.full((*mask.shape,2),np.nan)
                xy[mask]=z["xy"]
                power,focus=z["power"],z["reference"]
            valid=mask & np.isfinite(power)&(power>0)&np.isfinite(focus)&(focus>0)
            core=ndimage.binary_erosion(valid,structure=np.ones((3,3)),border_value=0)&(ring_sum(valid.astype("i4"))>=100)
            corners=(xy[:-1,:-1]+xy[1:,:-1]+xy[:-1,1:]+xy[1:,1:])/4
            r,c=np.nonzero(core)
            quads=np.stack([corners[r-1,c-1],corners[r-1,c],corners[r,c],corners[r,c-1]],axis=1)
            centres=xy[r,c]
            if not len(centres):
                continue
            margin=float(np.linalg.norm(quads-centres[:,None,:],axis=2).max())+1.
            for chip in chips:
                l,b,t,u=chip["frame"].bounds
                sel=(centres[:,0]>=l-margin)&(centres[:,0]<=t+margin)&(centres[:,1]>=b-margin)&(centres[:,1]<=u+margin)
                if not sel.any():
                    continue
                polys=shapely.polygons(quads[sel])
                assert np.all(shapely.is_valid(polys))
                relevant=shapely.intersects(polys,chip["frame"])
                if relevant.any():
                    chip["observations"].append((g,polys[relevant],
                        np.c_[power[r[sel],c[sel]],focus[r[sel],c[sel]]][relevant]))
    return count


def weighted_quantile(x,weights,q):
    order=np.argsort(x)
    cumulative=np.cumsum(weights[order])
    return x[order[np.searchsorted(cumulative,q*cumulative[-1],side="left")]]


def upper_decile_power_share(x,w):
    order=np.argsort(-x)
    v,w=x[order],w[order]
    cumulative=np.cumsum(w)
    fraction=np.clip(.1*cumulative[-1]-(cumulative-w),0,w)
    return float((fraction@v)/(w@v))


def contrast(samples,radius):
    p=np.concatenate([s[0] for s in samples])
    w=np.concatenate([s[1] for s in samples])
    distances=np.concatenate([s[2] for s in samples])
    if radius:
        w=np.where((distances>radius)[:,None],w,0)
    areas=w.sum(axis=0)
    out=dict(wake_area_m2=float(areas[0]),control_area_m2=float(areas[1]),
             wake_cells=int(np.count_nonzero(w[:,0])),control_cells=int(np.count_nonzero(w[:,1])),
             wake_kish_equivalent_cells=float(areas[0]**2/(w[:,0]@w[:,0])) if areas[0] else 0.)
    if not areas.all():
        return out
    for ci,key in enumerate(("rd","focused")):
        sets=[(p[w[:,j]>0,ci],w[w[:,j]>0,j]) for j in (0,1)]
        (x,wx),(y,wy)=sets
        hi,lo=(weighted_quantile(y,wy,q) for q in (.9,.1))
        out[key]=dict(mean_power_ratio_db=float(10*np.log10(np.average(x,weights=wx)/np.average(y,weights=wy))),
                      weighted_median_difference_db=float(10*np.log10(weighted_quantile(x,wx,.5)/weighted_quantile(y,wy,.5))),
                      posthoc_wake_brightest_tenth_power_share=upper_decile_power_share(x,wx),
                      posthoc_control_brightest_tenth_power_share=upper_decile_power_share(y,wy),
                      wake_fraction_below_control_p10=float(wx[x<lo].sum()/wx.sum()),
                      wake_fraction_above_control_p90=float(wx[x>hi].sum()/wx.sum()),
                      control_fraction_below_p10=float(wy[y<lo].sum()/wy.sum()),
                      control_fraction_above_p90=float(wy[y>hi].sum()/wy.sum()))
    return out


def measure(chip,unlabelled,point,reverse=False):
    frame,wake=chip["frame"],chip["wake"]
    target=wake.intersection(frame)
    outer=wake.buffer(600).intersection(frame).difference(unlabelled)
    pieces=list(chip["observations"])
    if reverse:
        pieces.reverse()
    seen=Polygon()
    total_observed=np.zeros(2)
    samples=[]
    for _,cells,p in pieces:
        cut=shapely.intersection(cells,frame)
        roll=shapely.coverage_union_all(shapely.get_parts(cells))
        weights=np.column_stack([shapely.area(shapely.intersection(cut,q)) for q in (target,outer)])
        total_observed+=weights.sum(0)
        if not seen.is_empty:
            prior=seen.intersection(frame)
            deduction=shapely.intersects(cut,prior)
            cut[deduction]=shapely.difference(cut[deduction],prior)
            weights=np.column_stack([shapely.area(shapely.intersection(cut,q)) for q in (target,outer)])
        seen=seen.union(roll)
        samples.append((p,weights,shapely.distance(cells,point)))
    outcomes={str(radius):contrast(samples,radius) for radius in (0,120,240)}
    n=outcomes["0"]
    assert abs(n["wake_area_m2"]-seen.intersection(target).area)<.01
    assert abs(n["control_area_m2"]-seen.intersection(outer).area)<.01
    return dict(wake_area_original_m2=float(wake.area),parts=len(pieces),groups=len({v[0] for v in pieces}),
                repeated_wake_observation_area_m2=max(0.,float(total_observed[0]-n["wake_area_m2"])),
                repeated_control_observation_area_m2=max(0.,float(total_observed[1]-n["control_area_m2"])),
                outcomes=outcomes),seen.intersection(target)


def main(cache):
    chips,single_point=chips_from_archive(cache)
    parts=load_observations(chips)
    # Geometries are all in the sea-grid writer's native UTM 33N metres.
    exclusion=unary_union([c["wake"] for c in chips]).buffer(120)
    supported=sorted([c for c in chips if c["observations"]],key=lambda s:s["wake"].area)
    seen=[]
    summary=[]
    for chip in supported:
        point=single_point(chip)
        first,covered=measure(chip,exclusion,point)
        last,again=measure(chip,exclusion,point,True)
        assert covered.symmetric_difference(again).area<.01
        if covered.area>0:
            seen.append(covered)
            summary.append(dict(chip=len(summary)+1,polygons=chip["polygons"],first=first,reverse=last))
    expected=json_file(ROOT/"channel_independent_sources/wake_geometry.json")["geometry_coverage"]["ten_actual_joint_support"]
    union=unary_union(seen).area
    assert expected["wake_label_files_with_positive_area"]==len(summary)==3
    assert abs(union-expected["overlap_with_wake_union_km2"]*1e6)<.5
    out=dict(source_chips=len(chips),authored_polygons=sum(v["polygons"] for v in chips),groups=10,parts=parts,
             supported_chips=len(summary),distinct_supported_wake_union_m2=union,
             between_chip_duplicate_area_m2=max(0.,sum(p.area for p in seen)-union),
             published_intersection_agreement_m2=abs(union-expected["overlap_with_wake_union_km2"]*1e6),
             interpolated_reference_members_used=len(supported),source_trajectories_used=False,
             historical_acquisitions=1,new_independent_acquisitions=0,grid_crs=32633,chip_crs=4326,results=summary)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cached_publisher_archive",type=Path)
    main(p.parse_args().cached_publisher_archive)
