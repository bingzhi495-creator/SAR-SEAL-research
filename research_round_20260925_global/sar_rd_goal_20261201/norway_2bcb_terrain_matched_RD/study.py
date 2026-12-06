"""Bounded same-window terrain-matched native VH comparison with independent physical labels."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
import zstandard

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OLD = BASE/"norway_2bcb_survey_geometry"
AXIS = BASE/"denmark_0674b9_fixed_axis_frequency"
DEN = BASE/"denmark_0674b9_hydrographic_echo_replay"
HYDRO = BASE/"norway_06685c_hydrographic_echo_transfer"
TERRAIN = "https://ws.geonorge.no/hoydedata/v1/punkt"
GROUPS = (26,27)
LAND = {"Skog","AapentOmraade","ÅpentOmråde","DyrketMark","Myr"}


def sha(body):
    return sha256(body).hexdigest()


def write(name,values):
    p=HERE/name
    b=(json.dumps(values,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if p.exists() and p.read_bytes()!=b:
        raise ValueError("New result differs from prior exact receipt")
    if not p.exists():
        p.write_bytes(b)
    return sha(b)


def query(hydro,points):
    requests=[]
    out=[]
    for offset in range(0,len(points),45):
        part=np.asarray(points[offset:offset+45]).round(2)
        b,r=hydro["get"](TERRAIN,32000,dict(koordsys=25833,punkter=json.dumps(part.tolist(),separators=(",",":"))))
        answer=json.loads(b)
        if answer["koordsys"]!=25833 or len(answer["punkter"])!=len(part):
            raise ValueError("Public authority point array does not fully reproduce requested map grid")
        for x,p in zip(part,answer["punkter"]):
            if np.max(abs(x-[p.get("x"),p.get("y")]))>.02:
                raise ValueError("Public agency changed point order or position")
        out.extend(answer["punkter"])
        requests.append(dict(bytes=r["bytes"],http=r["http"],sha256=r["sha256"],n=len(part)))
    return out,requests


def surface_class(q):
    z=q.get("z")
    if z is None:
        return None
    if q.get("terreng") in LAND and q.get("datakilde")=="dtm1" and 5<=z<=70:
        return "land"
    if q.get("terreng")=="Havflate" and z<=-5:
        return "water"
    return None


def landscape(hydro,datum,site):
    fw=Transformer.from_crs(4326,25833,always_xy=True)
    rv=Transformer.from_crs(25833,4326,always_xy=True)
    x,y=fw.transform(*site)
    xx,yy=np.meshgrid(325*np.arange(-4,5),325*np.arange(-4,5))
    centres=np.column_stack((x+xx.ravel(),y+yy.ravel()))
    observations,receipts=query(hydro,centres)
    initially=[i for i,q in enumerate(observations) if surface_class(q)]
    corners=centres[initially,None,:]+np.array([[-35,-35],[-35,35],[35,-35],[35,35]])
    peripheral,r=query(hydro,corners.reshape(-1,2))
    reported=dict(Counter(x.get("terreng") for x in observations))
    good=[]
    for k,i in enumerate(initially):
        q=observations[i]
        cl=surface_class(q)
        around=[q]+peripheral[4*k:4*k+4]
        if len(around)!=5 or any(surface_class(p)!=cl for p in around):
            continue
        if cl=="land" and np.ptp([p["z"] for p in around])>15:
            continue
        lon,lat=rv.transform(*centres[i])
        baseline=float(datum.transform(lon,lat,0,errcheck=True)[2])
        if not 15<baseline<45:
            raise ValueError("Official terrain transformation fails local published datum range")
        seed=dict(ordinal=i,kind=cl,xy=centres[i],distance=float(np.linalg.norm(centres[i]-[x,y])),
                  lon_lat=(lon,lat),base=baseline,physical_height=q["z"],ellipsoid=baseline+(q["z"] if cl=="land" else 0.))
        good.append(seed)
    return good,dict(url=TERRAIN,source_requests=receipts+r,centres_consumed=len(centres),
                     centre_terrain_classes=reported,branch_qualified_before_RF=dict(Counter(x["kind"] for x in good)),
                     usable_control_aperture_points_sampled=len(peripheral))


def previous_aperture(old,orbit,point,height,prod,g):
    captured=[]
    outer=old["group_plan"].__globals__
    original=outer["two_way"]

    def observe(o,p,t):
        captured.append(t.copy())
        return original(o,p,t)

    with patch.dict(outer,{"two_way":observe}):
        p=old["group_plan"](g,orbit,point,height,prod)
    if len(captured)!=6 or not all(len(t)==64 for t in captured):
        raise ValueError("Previous 64 measured packet clocks did not reproduce")
    return p,captured[0]


def geometries(old,orbit,band,plan,tx,points):
    q=plan["source_parameters"]
    cy,cx=plan["chunk_shape"]
    raw_left=plan["roi_chunks"][0]*cx
    raw_right=min(plan["shape"][1],(plan["roi_chunks"][-1]+1)*cx)
    corrected_right=raw_right-plan["chirp_n"]+1
    known_start=(old["BASE"]["GPS"]+timedelta(seconds=q["coarse_time"]-18+q["fine_time"])-old["T0"]).total_seconds()
    instantaneous=tx+q["rank"]*q["pri"]
    band_mid=known_start+(plan["shape"][0]-1)*q["pri"]/2
    steer=(instantaneous-band_mid)*band["nominal_steering_deg_per_s"]
    x0=old["C"]/2*(q["rank"]*q["pri"]+q["swst"]+band["range_correct_seconds"])
    dr=plan["sample_spacing_m"]
    dt=tx-tx.mean()
    sp,vel=orbit(tx),orbit(tx,1)
    viable=[]
    for item in points:
        pos=old["xyz"](item["lon_lat"],item["ellipsoid"])
        fre=-2*old["CARRIER"]/old["C"]
        relative=pos-sp
        angle=np.rad2deg(np.arcsin(np.sum(relative*vel,axis=1)/(np.linalg.norm(relative,axis=1)*np.linalg.norm(vel,axis=1))))
        az=float(np.max(abs(angle-steer)))
        ranges=old["two_way"](orbit,pos,tx)
        x=(ranges-x0)/dr
        if az>.14 or np.floor(x.min())-115<raw_left or np.floor(x.max())+116>=corrected_right:
            continue
        f=fre*(ranges@dt)/(dt@dt)
        viable.append(item|dict(path=ranges,r0=x0,slant=float(x.mean()),folded=(f*q["pri"]+.5)*64%64,squint=az))
    return viable


def match(points):
    land=[q for q in points if q["kind"]=="land"]
    water=[q for q in points if q["kind"]=="water"]
    if not land or not water:
        return []
    r=np.abs(np.array([q["slant"] for q in land])[:,None]-[q["slant"] for q in water])
    f=np.abs((np.array([q["folded"] for q in land])[:,None]-[q["folded"] for q in water]+32)%64-32)
    extra=(np.array([q["distance"] for q in land])[:,None]+[q["distance"] for q in water])/4000
    cost=np.where((r<=160)&(f<=5),r/160+f/5+extra,1e6)
    ii,jj=linear_sum_assignment(cost)
    selected=sorted((cost[i,j],i,j) for i,j in zip(ii,jj) if cost[i,j]<1e6)[:4]
    return [(land[i],water[j],float(r[i,j]),float(f[i,j])) for _,i,j in selected]


def raw_rc(old,plan,previous):
    h,w=plan["chunk_shape"]
    row=plan["raw_chunk_row"]
    start=plan["aperture"].start-row*h
    blocks=[]
    receipts=[]
    for j,r0 in zip(plan["roi_chunks"],previous["echo_receipts"],strict=True):
        u=plan["prefix"]+f"echo/c/{row}/{j}"
        b,r=old["BASE"]["read"](u,800000)
        if r["sha256"]!=r0["sha256"] or r["bytes"]!=r0["bytes"]:
            raise ValueError("An old public original waveform object did not revalidate")
        z=zstandard.ZstdDecompressor().decompress(b,max_output_size=h*w*8)
        n=min(w,plan["shape"][1]-j*w)
        blocks.append(np.frombuffer(z,dtype="<c8").reshape(h,w)[start:start+64,:n])
        receipts.append(r)
    q=plan["source_parameters"]
    t=np.arange(plan["chirp_n"])/plan["fs"]
    chirp=np.exp(2j*np.pi*(q["tx_pulse_start_freq"]*t+q["tx_ramp_rate"]*t*t/2))/np.sqrt(len(t))
    full=np.hstack(blocks).astype(np.complex128)
    rc=fftconvolve(full,chirp[None,::-1].conj(),axes=1,mode="valid")
    if not np.allclose(rc[5,33],np.vdot(chirp,full[5,33:33+len(t)]),rtol=1e-9,atol=1e-8):
        raise ValueError("Exact range compression did not pass direct summation")
    return rc,receipts


def readouts(old,ax,den,plan,rc,pairs):
    sample=plan["sample_spacing_m"]
    offset=plan["roi_chunks"][0]*plan["chunk_shape"][1]
    observed=[]
    for a,b,_,_ in pairs:
        q={}
        for target in (a,b):
            path=target["path"]
            table=ax["demodulate"](rc,path,path,target["r0"]+offset*sample,old["CARRIER"],sample,old["C"])
            q[target["kind"]]=den["comparisons"](ax,ax["os_plane"](table))["local_3x3"]
        observed.append(q)
    return observed


def summary(items):
    q=lambda x:np.quantile(x,[0,.5,1]).tolist() if x else None
    return dict(paired_observations=len(items),category_readout={
        cls:dict(actual_8dB_and_equal_guard_passes=sum(x[cls]["joint_pass"] for x in items),
                 OS_dB_min_median_max=q([x[cls]["central_db"] for x in items]))
        for cls in ("land","water")},
        land_minus_water_OS_dB_min_median_max=q([x["land"]["central_db"]-x["water"]["central_db"] for x in items]),
        land_higher_OS=sum(x["land"]["central_db"]>x["water"]["central_db"] for x in items))


def run():
    old=runpy.run_path(str(OLD/"measure.py"))
    den=runpy.run_path(str(DEN/"study.py"))
    ax=runpy.run_path(str(AXIS/"study.py"))
    hydro=runpy.run_path(str(HYDRO/"study.py"))
    prev=json.loads((OLD/"receipt.json").read_bytes())
    old_g={q["group"]:q for q in prev["native"]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        s=pool.submit(old["survey_site"])
        o=pool.submit(old["orbit_data"])
        p=pool.submit(old["production"])
        site,s1,s2=s.result()
        orb,meta=o.result()
        _,bands,part=p.result()
    if meta["sha256"]!=prev["precise_orbit_receipt"]["sha256"] or (
            [r["sha256"] for r in part]!=[r["sha256"] for r in prev["exact_production_receipts"]]):
        raise ValueError("Known orbit or production ancillary hashes differ")
    with TemporaryDirectory(prefix="norway_2bcb_terrain_") as d:
        geoid,elev=hydro["height_model"](Path(d)/"h.tif")
        locations,terrain=landscape(hydro,geoid,site)
    geometry={}
    picked={}
    prereg={}
    for g in GROUPS:
        p,tx=previous_aperture(old,orb,site,prev["registered_height_baseline_m"],bands,g)
        if [p["aperture"].start,p["aperture"].stop]!=old_g[g]["aperture_rows_zero_based"] or (
                p["packet_utc_bound"]!=old_g[g]["selected_packet_UTC_support"]) or (
                [r["sha256"] for r in p["meta"]]!=[r["sha256"] for r in old_g[g]["source_header_receipts"]]):
            raise ValueError("Old packet windows, time or public metadata are not identical")
        geometry[g]=p
        c=geometries(old,orb,bands[f"IW{g-24}"],p,tx,locations)
        chosen=match(c)
        picked[g]=chosen
        prereg[g]=dict(geographic_and_native_source_pass=dict(Counter(q["kind"] for q in c)),
                       actual_pairs_bound=len(chosen),waveform_chunks=len(p["roi_chunks"]),
                       controlled_patch_plan_sha256=sha(json.dumps([(i["ordinal"],j["ordinal"]) for i,j,_,_ in chosen]).encode()))
    lock=write("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),executable_sha256=sha(Path(__file__).read_bytes()),
        original_verified_geometry_sha256=sha((OLD/"receipt.json").read_bytes()),public_topo_response_sha256=[q["sha256"] for q in terrain["source_requests"]],
        original_fixed_64_aperture_by_IW_group=prereg,original_public_terrain_and_wave_points_committed=True,waveform_not_open_before_commit=True))
    print("Independent terrain classes and physical eligibility locked",prereg,flush=True)
    rows={}
    receipt={}
    for g in GROUPS:
        if not picked[g]:
            continue
        rc,b=raw_rc(old,geometry[g],old_g[g])
        readings=readouts(old,ax,den,geometry[g],rc,picked[g])
        rows[g]=summary(readings)
        receipt[g]=dict(waveform_receipts=b,bounded_pairs_distinct_slant_diff_samples_max=max(q[2] for q in picked[g]),
            bounded_pairs_folded_Doppler_diff_bins_max=max(q[3] for q in picked[g]))
    result=dict(prelock_sha256=lock,civil_Kartverket_terrain=terrain,regional_actual_HREF=elev,
        genuine_old_window_metadata_sha256_reproduced=True,original_source_response_by_group=receipt,
        conditional_control_comparisons_by_group=rows,original_survey_and_orbit_bytes=sum(x["bytes"] for x in [s1,s2,meta]),
        known_land_water_population_accuracy_scored=False,empty_water_truth_available=False,
        formally_qualified_radar_scenes_scored=0,source_points_or_echoes_persisted=False)
    write("audit.json",result)
    print(json.dumps(rows,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
