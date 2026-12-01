"""Blind-map scoring with full denominators and an independent accounting of common geographic support."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from shapely.geometry import Point,shape
from shapely.ops import transform
from shapely.prepared import prep

from mosaic import OUT,ROOT,LOCAL,TEST,load,save,sources,focused_path
from affine import Affine
from pyproj import Transformer
import rasterio.features
sys.path.insert(0,str(ROOT/"teacher_cohort_overlap"))
from score import identity_and_score,match_operating_points
from evaluate import detections
from score_ground import geocode,reference_by_product,xyz


def score(mode):
    master=focused_path(TEST)
    local=LOCAL/TEST
    mask=np.load(local/"support.npy",mmap_mode="r")
    meta=load(master/"image.json")
    grid=Affine(*meta["affine"])
    inv=~grid
    to_utm=Transformer.from_crs(4326,meta["epsg"],always_xy=True)
    to_wgs=Transformer.from_crs(meta["epsg"],4326,always_xy=True)
    cover,_,_=sources(TEST)
    f,=load(cover/"water_ne.geojson")["features"]
    water=shape(f["geometry"])
    sea=prep(water)
    product=f["properties"]["product"]
    area=f["properties"]["area_km2"]
    truth=reference_by_product(cover/"source.csv",{product:sea})[product]
    if Counter(t for t,_ in truth)!=Counter(ship=154,nonship=128,uncertain=59):
        raise ValueError("Registered denominator changed")
    local_data=local/mode
    if mode=="full_focused":
        with np.load(master/"source_components.npz",allow_pickle=False) as a:
            y,x,value,ship=[a[k] for k in ("y","x","score","classified")]
    else:
        if not (OUT/("scan_"+mode+".json")).is_file():
            raise ValueError("Whole grid has not yet been scanned")
        cs,vs=[np.load(local_data/(key+".npy"),mmap_mode="r") for key in ("center","vessel")]
        scratch=LOCAL/"component_scratch"
        scratch.mkdir(exist_ok=True)
        y,x,value,ship=detections(cs,vs,scratch)
    xx,yy=grid*(x+.5,y+.5)
    lon,lat=to_wgs.transform(xx,yy)
    in_sea=np.array([sea.covers(Point(o,a)) for o,a in zip(lon,lat)],dtype=bool)
    supported=mask[y,x]>0
    positions=np.stack([p for _,p in truth])
    event_lon=np.degrees(np.arctan2(positions[:,1],positions[:,0]))
    event_lat=np.degrees(np.arctan2(positions[:,2],np.hypot(positions[:,0],positions[:,1])))
    u,v=inv*to_utm.transform(event_lon,event_lat)
    valid_event=mask[np.floor(v).astype(int),np.floor(u).astype(int)]>0
    covered={i for i,z in enumerate(valid_event) if z and truth[i][0]=="ship"}
    report=dict(mode=mode,day=TEST,reference_roles=dict(Counter(k for k,_ in truth)),original_water_km2=area,
        reference_centres_on_rd_support=dict(Counter(truth[i][0] for i in np.flatnonzero(valid_event))),
        full_scene_objects=int(len(ship)),full_scene_vessel=int(ship.sum()),inside_water_vessel=int((in_sea&ship).sum()),
        inside_water_and_supported_vessel=int((in_sea&ship&supported).sum()),operating_points={})
    for k,filt in (("author_vessel",ship),("all_centres",np.ones_like(ship,dtype=bool))):
        take=filt&in_sea
        if mode!="full_focused":
            take&=supported
        calls=[(float(value[i]),xyz(lat[i],lon[i]),"raster") for i in np.flatnonzero(take)]
        found,s=identity_and_score(truth,calls,area,None)
        if k=="author_vessel":
            save(LOCAL/("reference_matches_"+mode+".json"),sorted(found))
        report["operating_points"][k]=dict(original_domain=s,supported_reference_tp=len(found&covered),
            supported_reference_fn=len(covered-found),recall_among_supported_reference_centres=len(found&covered)/len(covered),
            matched_references_with_centres_outside_support=len(found-covered))
    if mode=="full_focused":
        known=load(ROOT/"teacher_cohort_overlap"/("score_official_"+TEST+".json"))["teacher"]["classified_vessel"]
        assert known==report["operating_points"]["author_vessel"]["original_domain"]
    else:
        prior=load(master/"image.json")
        assert prior["shape"]==list(mask.shape)
    save(OUT/("score_"+mode+".json"),report)


def support():
    master=focused_path(TEST)
    local=LOCAL/TEST
    meta=load(master/"image.json")
    grid=Affine(*meta["affine"])
    support=np.load(local/"support.npy",mmap_mode="r")
    physical=[np.load(master/(k+"_physical.npy"),mmap_mode="r") for k in ("VV","VH")]
    fold,_,_=sources(TEST)
    f,=load(fold/"water_ne.geojson")["features"]
    sea=transform(Transformer.from_crs(4326,meta["epsg"],always_xy=True).transform,shape(f["geometry"]))
    inv=~grid
    x0,y0,x1,y1=sea.bounds
    lx,ly=inv*(x0,y1)
    rx,ry=inv*(x1,y0)
    x1,x2=max(0,int(np.floor(lx))),min(support.shape[1],int(np.ceil(rx)))
    y1,y2=max(0,int(np.floor(ly))),min(support.shape[0],int(np.ceil(ry)))
    total=rd=intersection=0
    for y in range(y1,y2,256):
        end=min(y+256,y2)
        roi=rasterio.features.geometry_mask([sea],(end-y,x2-x1),grid*Affine.translation(x1,y),invert=True)
        window=np.s_[y:end,x1:x2]
        measured=roi&(support[window]>0)
        total+=int(roi.sum())
        rd+=int(measured.sum())
        intersection+=int((measured&physical[0][window]&physical[1][window]).sum())
    report=dict(grid_sea_pixels=total,observed_rd_pixels_in_sea=rd,observed_rd_and_focused_positive_pixels_in_sea=intersection,
         rd_fraction=rd/total,joint_fraction=intersection/total,original_exposure_km2=f["properties"]["area_km2"],
         pixel_count_rd_km2=rd/10000,common_10m_grid=True)
    save(OUT/"support.json",report)


def compare():
    methods=("raw","rd","focused","full_focused")
    sets={k:set(load(LOCAL/("reference_matches_"+k+".json"))) for k in methods}
    mos=load(OUT/"score_rd.json")
    registered=mos["operating_points"]["author_vessel"]["original_domain"]
    pairs={}
    for mode in ("raw","focused","full_focused"):
        a,b=sets["rd"],sets[mode]
        pairs[mode]=dict(both=len(a&b),mapped_rd_only=len(a-b),comparator_only=len(b-a),neither=154-len(a|b))
    cover,src,_=sources(TEST)
    f,=load(cover/"water_ne.geojson")["features"]
    scene=f["properties"]["product"]
    region={scene:prep(shape(f["geometry"]))}
    pieces={str(p["properties"]["id"]):prep(shape(p["geometry"])) for p in load(cover/"searchable.geojson")["features"]}
    events=reference_by_product(cover/"source.csv",region)[scene]
    args=SimpleNamespace(validation=src/"native",safe=ROOT/"engineering_local/safe_annotations",
        format="projected",predictions=cover/"base_zero100.json")
    previous=geocode(args,region,pieces,379)[scene]
    matched=match_operating_points(events,previous,f["properties"]["area_km2"],registered)
    raw=load(OUT/"score_raw.json")["operating_points"]["author_vessel"]["original_domain"]
    raw_matched=match_operating_points(events,previous,f["properties"]["area_km2"],raw)
    save(OUT/"comparison.json",dict(known_reference_identity_intersection=pairs,
        previous_VH_box_posthoc_tied_groups_on_same_day=matched,
        previous_VH_box_compared_with_unmapped_RD=raw_matched))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("rd","raw","focused","full_focused","support","compare"))
    mode=p.parse_args().mode
    if mode=="support":
        support()
    elif mode=="compare":
        compare()
    else:
        score(mode)
