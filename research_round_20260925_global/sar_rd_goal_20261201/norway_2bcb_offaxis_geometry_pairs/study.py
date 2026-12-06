"""Increase only the independent terrain-sampling density in the exact historical two patches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRE=ROOT/"norway_2bcb_terrain_matched_RD"


def sha(x):
    return sha256(x).hexdigest()


def save(name,body):
    p=HERE/name
    b=(json.dumps(body,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if p.exists() and p.read_bytes()!=b:
        raise ValueError("Changed immutable output")
    if not p.exists():
        p.write_bytes(b)
    return sha(b)


def region(tools,hydro,datum,site):
    fw=Transformer.from_crs(4326,25833,always_xy=True)
    rv=Transformer.from_crs(25833,4326,always_xy=True)
    x,y=fw.transform(*site)
    xx,yy=np.meshgrid(162.5*np.arange(-8,9),162.5*np.arange(-8,9))
    pts=np.column_stack((xx.ravel()+x,yy.ravel()+y))
    center,r=tools["query"](hydro,pts)
    classify=tools["surface_class"]
    active=[i for i,v in enumerate(center) if classify(v)]
    more,rr=tools["query"](hydro,(pts[active,None,:]+np.array([[-35,-35],[-35,35],[35,-35],[35,35]])).reshape(-1,2))
    out=[]
    for j,i in enumerate(active):
        v=center[i]
        cl=classify(v)
        ring=[v]+more[j*4:j*4+4]
        if any(classify(w)!=cl for w in ring) or (cl=="land" and np.ptp([w["z"] for w in ring])>15):
            continue
        lonlat=rv.transform(*pts[i])
        base=float(datum.transform(*lonlat,0,errcheck=True)[2])
        if not 15<base<45:
            raise ValueError("Physical water/land height could not be verified")
        out.append(dict(ordinal=i,kind=cl,xy=pts[i],distance=float(np.linalg.norm(pts[i]-[x,y])),
                        lon_lat=lonlat,ellipsoid=base+(v["z"] if cl=="land" else 0.)))
    return out,dict(coarse_region_shell_centres=len(pts),periphery_calls_actual_count=len(more),
                    coast_core=dict(Counter(v["kind"] for v in out)),receipts=r+rr)


def capacity(c):
    land=[q for q in c if q["kind"]=="land"]
    sea=[q for q in c if q["kind"]=="water"]
    a=np.abs(np.asarray([q["slant"] for q in land])[:,None]-[q["slant"] for q in sea])
    b=np.abs((np.asarray([q["folded"] for q in land])[:,None]-[q["folded"] for q in sea]+32)%64-32)
    geom = (a<=160)&(b<=5)
    i,j=linear_sum_assignment(~geom)
    return dict(land=len(land),water=len(sea),cross_class_near_range_only_pairs=int((a<=160).sum()),
        cross_class_near_Doppler_only_pairs=int((b<=5).sum()),cross_class_joint_pairs=int(geom.sum()),
        simultaneous_maximum_no_reuse=int(geom[i,j].sum()),
        nearest_folded_gap_when_range_legal_min=float(b[a<=160].min()) if np.any(a<=160) else None)


def run():
    prev=runpy.run_path(str(PRE/"study.py"))
    old=runpy.run_path(str(prev["OLD"]/"measure.py"))
    den=runpy.run_path(str(prev["DEN"]/"study.py"))
    ax=runpy.run_path(str(prev["AXIS"]/"study.py"))
    hydro=runpy.run_path(str(prev["HYDRO"]/"study.py"))
    older=json.loads((prev["OLD"]/"receipt.json").read_bytes())
    previous={
        q["group"]:q for q in older["native"]}
    reduced=json.loads((PRE/"prelock.json").read_bytes())["original_fixed_64_aperture_by_IW_group"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        a=pool.submit(old["survey_site"])
        b=pool.submit(old["orbit_data"])
        c=pool.submit(old["production"])
        site,*_=a.result()
        orbit,orb=b.result()
        _,band,prod=c.result()
    if orb["sha256"]!=older["precise_orbit_receipt"]["sha256"] or (
            [q["sha256"] for q in prod]!=[q["sha256"] for q in older["exact_production_receipts"]]):
        raise ValueError("Published physically registered source chain changed")
    with TemporaryDirectory(prefix="norway_2bcb_dense_grid_") as d:
        datum,geo_source=hydro["height_model"](Path(d)/"geoid.tif")
        all_points,record=region(prev,hydro,datum,site)
    model={}
    eligible={}
    obj={}
    previous_memberships={}
    for g in prev["GROUPS"]:
        p,tx=prev["previous_aperture"](old,orbit,site,older["registered_height_baseline_m"],band,g)
        known=previous[g]
        if [q["sha256"] for q in p["meta"]]!=[q["sha256"] for q in known["source_header_receipts"]] or (
                [p["aperture"].start,p["aperture"].stop]!=known["aperture_rows_zero_based"]):
            raise ValueError("Exact old packet data changed")
        obj[g]=p
        c=prev["geometries"](old,orbit,band[f"IW{g-24}"],p,tx,all_points)
        thin=[v|dict(ordinal=(v["ordinal"]//17//2)*9+v["ordinal"]%17//2) for v in c
              if v["ordinal"]//17%2==0 and v["ordinal"]%17%2==0]
        old_pairs=prev["match"](thin)
        order=[(k["ordinal"],j["ordinal"]) for k,j,_,_ in old_pairs]
        if len(order)!=reduced[str(g)]["actual_pairs_bound"] or (
                sha(json.dumps(order).encode())!=reduced[str(g)]["controlled_patch_plan_sha256"]):
            raise ValueError("Coarser existing waveform-independent control placement differs")
        old_id=lambda i:(i//9)*34+(i%9)*2
        previous_memberships[g]={(old_id(k),old_id(j)) for k,j in order}
        eligible[g]=prev["match"](c)
        model[g]=dict(old=capacity(thin),denser=capacity(c),
            pair_membership_only_sha256=sha(json.dumps([(a["ordinal"],b["ordinal"]) for a,b,*_ in eligible[g]]).encode()))
    lock=save("prelock.json",dict(protocol=sha((HERE/"PROTOCOL.md").read_bytes()),code=sha(Path(__file__).read_bytes()),
        prior_control_prelock_sha=sha((PRE/"prelock.json").read_bytes()),density_plan=model,executed_before_any_current_echo=True))
    print("Geometry-first denser control plan",model,flush=True)
    waves={}
    measured={}
    for g,pairs in eligible.items():
        if not {(a["ordinal"],b["ordinal"]) for a,b,*_ in pairs}-previous_memberships[g]:
            continue
        rc,r=prev["raw_rc"](old,obj[g],previous[g])
        measures=prev["readouts"](old,ax,den,obj[g],rc,pairs)
        new=[v for q,v in zip(pairs,measures) if (q[0]["ordinal"],q[1]["ordinal"]) not in previous_memberships[g]]
        waves[g]=r
        measured[g]=dict(all_selected=prev["summary"](measures),only_new_selected=prev["summary"](new))
    out=dict(prelock_sha256=lock,public_Kartverket_terrain=record,official_HREF=geo_source,
        fixed_admitted_comparisons=measured,waveform_object_receipts=waves,scored_formal_whole_scene=False,
        no_original_raw_or_terrain_positions_written=True,exact_former_geometry_reproduced=True)
    save("audit.json",out)
    print(json.dumps(measured,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
