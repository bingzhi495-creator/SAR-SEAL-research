"""Measure anonymous AIS-conditioned range walk and phase in disjoint Norwegian apertures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from zstandard import ZstdDecompressor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PREVIOUS = BASE / "norway_06685c_fixed_AIS_echo_response"
AREA = BASE / "norway_06685c_focused_clock_water"
AIS = BASE / "norway_06685c_ais_grid_membership"
BLIND = BASE / "norway_06685c_blind_OS_CFAR"
N = 64
CONTROL = ((-24,0),(24,0),(0,-8),(0,8))
DOPPLER = np.array([-9,-8,-7,-1,0,1,7,8,9])
LAGS = np.arange(-84,85)
CENTRES = np.arange(-25,26)
OUTERS = np.r_[-np.arange(12,60),np.arange(12,60)]
RANK = 72
HANN = np.hanning(N)
FOURIER = np.exp(-2j * np.pi * DOPPLER[:,None] * np.arange(N)[None,:]/N)
GATE_DB = 8.


def sha(body):
    return sha256(body).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def put(name,value):
    path = HERE / name
    body = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes()!=body:
            raise ValueError(f"Run changed the existing {name}; use an isolated replay")
    else:
        path.write_bytes(body)
    return sha(body)


def same_cell(base, geo, g, start, positions, cell, data):
    m = base["M"]
    study = m["STUDY"]
    points = np.array(cell)[None,:,None]*250 + np.array([[[0,0,250,250],[0,250,0,250]]])
    lon,lat = study["INVERSE"].transform(points[:,0,:],points[:,1,:])
    part = geo[g]
    observe = part["times"][start:start+N]
    if len(observe)!=N:
        return False
    for t in (observe[0],observe.mean(),observe[-1]):
        check=m["interpolated"](positions,t,30.)
        if check is None or m["cell_at"](check[0],250)!=cell:
            return False
    settings = part["aperture"]
    time,axes,command,width,guard,_,_ = settings
    orbit = data["production"]["orbit"]
    carrier = data["production"]["carrier"]
    source = base["src"]
    h = study["CORE"]["altitude"](part["heights"],lon,lat)
    xyz = lambda heights: source.GEO.xyz(lon,lat,heights)
    support, phase, lo, hi = study["span"](
        np.array([0]),np.array([start]),xyz,h,orbit,time,axes,command,carrier,guard
    )
    a,b = width[6]
    return bool(support[0] and phase[0]>=.5 and lo["focus"][0]>=a+.05 and hi["focus"][0]<=b-.05)


def pack_window(base, data, geo, track, g, start):
    source = base["src"]
    h = data["packets"][g][0]
    part = geo[g]
    t = part["times"][start:start+N]
    mid = float(t.mean())
    moving, stationary, _ = base["trajectory"](track,mid,part)
    tx=t-h["rank"]*h["pri"]
    o=part["orbit"]
    primary = base["path"](o,moving,tx,0.)
    fixed = base["path"](o,stationary,tx,0.)
    reverse = base["path"](o,lambda times,height: moving(2*mid-times,height),tx,0.)
    models = dict(moving=(primary,primary), fixed_lag=(np.full(N,primary.mean()),primary),
                  stationary=(fixed,fixed), reverse_velocity=(reverse,reverse))
    origin=part["aperture"][-1][0 if g==30 else 1]
    dr=source.C/(2*source.FS)
    px=np.asarray([(v[0]-origin)/dr for v in models.values()])
    first=int(np.floor(px.min()))+int(min(LAGS))
    stop=int(np.floor(px.max()))+int(max(LAGS))+2
    chirp=round(source.FS*h["tx_pulse_length"])
    if first<0 or stop>23684-chirp+1:
        return None
    yr=tuple(range(start//89,(start+N-1)//89+1))
    xr=tuple(range(first//1481,(stop+chirp-2)//1481+1))
    return dict(g=g,start=start,yr=yr,xr=xr,origin=float(origin),dr=float(dr),models=models,
                migration=float(np.ptp(px[0])),carrier=data["production"]["carrier"])


def plan(base,data,track,keys,geometry):
    old,_,_ = base["prelock"](data,track,keys,geometry,read(AIS/"audit.json"))
    voxels = {g:set() for g in base["src"].GROUPS}
    samples = []
    for g,key,start,*_ in old:
        points=track[key]
        part=geometry[g]
        t=part["times"]
        mid=float(t[start:start+N].mean())
        cell=base["M"]["cell_at"](base["M"]["interpolated"](points,mid,30.)[0],250)
        if not same_cell(base,geometry,g,start,points,cell,data):
            raise ValueError("Archived original aperture failed its published underlying geometry")
        original=pack_window(base,data,geometry,points,g,start)
        if original is None:
            raise ValueError("Original reference center does not support the fixed aperture readout")
        alternate=None
        try_order=(start+64,start-64)
        for k in try_order:
            if k in base["M"]["STUDY"]["STARTS"] and same_cell(base,geometry,g,k,points,cell,data):
                alternate=pack_window(base,data,geometry,points,g,k)
                if alternate is not None:
                    break
        for w in (original,alternate):
            if w is not None:
                voxels[g].update(product(w["yr"],w["xr"]))
        samples.append((g,key,original,alternate))
    targets=tuple((g,y,x) for g,group in sorted(voxels.items()) for y,x in sorted(group))
    if len(targets)>80:
        raise ValueError("Targeted cache read exceeds the preregistered 80-block bound")
    pairs = [a for _,_,_,a in samples if a is not None]
    offsets = [a["start"]-p["start"] for _,_,p,a in samples if a is not None]
    lock=dict(original_view_encounters=len(samples),distinct_Kystverket_keys=len({k for _,k,_,_ in samples}),
        eligible_pair_encounters=len(pairs),plus64_pulse_pairs=offsets.count(64),minus64_pulse_pairs=offsets.count(-64),
        original_groups={g:sum(x[0]==g for x in samples) for g in voxels},
        declared_echo_block_counts={g:len(v) for g,v in voxels.items()},
        anonymous_storage_plan_sha256=sha(json.dumps(targets,separators=(",",":")).encode()),
        protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),echo_blocks_read_before_commit=0)
    return samples,targets,lock


def wave(base,nor,cache,targets):
    src=base["src"]
    inventory={g:nor["inventory"](g) for g in src.GROUPS}
    witnesses=[]
    for g,(sizes,_) in inventory.items():
        address=src.ROOT+f"burst_{g}/echo/c/0/0"
        b,rec=nor["retry"](src.SOURCE.read,address,340000,class_="public_transport_witness")
        a=nor["cache_tile"](cache,g,0,0).read_bytes()
        if len(b)!=sizes[0,0] or sha(a)!=sha(b):
            raise ValueError("Representative official public block differs from the named ordinary cache")
        witnesses.append(rec)
    def one(key):
        g,y,x=key
        b=nor["cache_tile"](cache,g,y,x).read_bytes()
        if len(b)!=inventory[g][0][y,x]:
            raise ValueError("Prospectively selected ordinary cache object differs from published inventory")
        a=ZstdDecompressor().decompress(b,max_output_size=89*1481*8)
        a=np.frombuffer(a,dtype="<c8").reshape(89,-1)[:,:min(1481,23684-x*1481)]
        if not np.isfinite(a).all() or not np.any(a):
            raise ValueError("Invalid genuine cached public signal array")
        return key,a,len(b),sha(b)
    with ThreadPoolExecutor(max_workers=6) as pool:
        blocks=list(pool.map(one,targets))
    receipt=dict(local_existing_echo_bytes=sum(n for _,_,n,_ in blocks),
        opaque_read_commitment=sha("".join(digest for _,_,_,digest in blocks).encode()),
        checked_existing_objects=len(blocks),verified_public_witnesses=witnesses,
        inventory_metadata=[v[1] for v in inventory.values()])
    return {k:a for k,a,_,_ in blocks}, receipt


def surface(rc,offset,lag_m,phase_m,carrier,origin,dr,c):
    coords=(lag_m-origin)/dr-offset
    sample=coords[:,None]+LAGS
    left=np.floor(sample).astype(int)
    if left.min()<0 or left.max()+1>=rc.shape[1]:
        raise ValueError("Planned fractional readout leaves the verified full range support")
    phase=np.exp(4j*np.pi*carrier/c*(phase_m-phase_m.mean()))
    rows=np.arange(N)[:,None]
    f=sample-left
    interpolated=rc[rows,left]*(1.-f)+rc[rows,left+1]*f
    power=abs(FOURIER @ (interpolated*(HANN*phase)[:,None]))**2
    train=power[:,CENTRES[:,None]+OUTERS+84]
    ordered=np.partition(train,RANK-1,axis=2)[:,:,RANK-1]
    if not np.isfinite(power).all() or not np.all(ordered>0):
        raise ValueError("Invalid fractional-coherent power or native training cell")
    return power[:,CENTRES+84]/ordered


def find(values, lag, doppler, local):
    z=1 if local else 0
    f=np.searchsorted(DOPPLER,np.arange(doppler-z,doppler+z+1))
    return float(values[np.ix_(f,lag+25+np.arange(-z,z+1))].max())


def score(base, tiles, window, data):
    g=window["g"]
    source=base["src"]
    h=data["packets"][g][0]
    iq=base["iq_frame"](tiles,g,window["start"],window["yr"],window["xr"])
    t=np.arange(round(source.FS*h["tx_pulse_length"]))/source.FS
    chirp=np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(len(t))
    rc,_,checks=source.API["SWANSEA"]["compress"](iq,chirp)
    rc_shift=window["xr"][0]*1481
    models={name:surface(rc,rc_shift,lag,phase,window["carrier"],window["origin"],window["dr"],source.C)
            for name,(lag,phase) in window["models"].items()}
    result=dict(numeric=checks, migration=window["migration"])
    for name,local in (("exact",False),("local_3x3",True)):
        true=find(models["moving"],0,0,local)
        null=[find(models["moving"],l,d,local) for l,d in CONTROL]
        score_db=float(10*np.log10(true))
        result[name]=dict(same_Doppler_OS_contrast_db=score_db,
            outnumbers_as_strict_control_winner=bool(true>max(null)),
            supported=bool(true>max(null) and score_db>=GATE_DB),
            true_minus_displaced_max_db=float(10*np.log10(true/max(null))),
            comparison_db={tag:float(10*np.log10(true/find(q,0,0,local)))
                           for tag,q in models.items() if tag!="moving"})
    return result


def synthetic():
    k=5
    phase=2*np.pi*k*np.arange(N)/N
    x=np.exp(-1j*phase)
    correct=abs(sum(HANN*x*np.exp(1j*phase)))
    reversed=abs(sum(HANN*x*np.exp(-1j*phase)))
    if correct<=31.49 or reversed>=.01:
        raise ValueError("Synthetic phase sign validation failed")
    return dict(expected_coherent_magnitude=31.5,measured=correct,wrong_sign=reversed)


def quantile(x):
    return np.quantile(x,[0.,.5,1.]).tolist() if len(x) else None


def summarize(rows):
    result={}
    for mode in ("exact","local_3x3"):
        result[mode]={}
        for which in (0,1):
            cases=[(k,out[which][mode]) for _,k,*out in rows if out[which] is not None]
            true=[q for _,q in cases]
            result[mode][("original","disjoint")[which]]=dict(eligible_encounters=len(cases),
                encounters_exceeding_every_equal_window_control=sum(q["outnumbers_as_strict_control_winner"] for q in true),
                supported_encounters=sum(q["supported"] for q in true), known_keys_with_support=len({k for k,q in cases if q["supported"]}),
                signed_OS_contrast_db_min_median_max=quantile([q["same_Doppler_OS_contrast_db"] for q in true]),
                moving_minus_comparison_db_min_median_max={k:quantile([q["comparison_db"][k] for q in true])
                    for k in ("fixed_lag","stationary","reverse_velocity")})
        pairs=[(key,a[mode],b[mode]) for _,key,a,b in rows if b is not None]
        joint=[key for key,a,b in pairs if a["supported"] and b["supported"]]
        result[mode]["paired_support"]=dict(eligible_pairs=len(pairs), supported_both_encounters=len(joint),
                                           supported_both_distinct_keys=len(set(joint)))
    return result


def main(raw,historical):
    base=runpy.run_path(str(PREVIOUS/"measure.py"))
    nor=runpy.run_path(str(BLIND/"detect.py"))
    m=base["M"]
    src=base["src"]
    original_read=src.SOURCE.read
    with patch.object(src.SOURCE,"read",lambda *a,**k:base["transient_retry"](original_read,*a,**k)):
        historical_region,extent,_=m["old_regions"](historical)
        track,ais=nor["retry"](m["acquire"],extent)
        data=base["geometry_retry"]()
        _,keys=m["historic_keys"](track,historical_region,data["packets"])
        geo,metadata=m["cells_and_times"](data,read(AREA/"audit.json"))
        samples,todo,lock=plan(base,data,track,keys,geo)
        locked=put("prelock.json",lock)
        fixture=synthetic()
        print("Fixed AIS encounter and non-overlap aperture plan committed before waveform reads.",lock,flush=True)
        cache=raw.resolve(strict=True)
        if cache.name!="private" or cache.parent.name!="norway_rd_search":
            raise ValueError("Only the historical ordinary RFInject cache may be used")
        tiles,receipt=wave(base,nor,cache,todo)
    rows=[(g,k,score(base,tiles,a,data),score(base,tiles,b,data) if b is not None else None)
          for g,k,a,b in samples]
    metrics=summarize(rows)
    numerics=[q["numeric"] for _,_,a,b in rows for q in (a,b) if q is not None]
    outcome=dict(prelock_sha256=locked,metrics=metrics,official_AIS_aggregate_receipt=ais,
        public_geometry_bytes=sum(x["bytes"] for x in metadata),verified_original_public_wave_source=receipt,
        physically_joint_numeric_error=max(t["direct_time_relative_error"] for t in numerics),
        physically_joint_parseval_error=max(t["relative_parseval_error"] for t in numerics),
        applied_range_walk_samples_min_median_max=quantile([q["migration"] for _,_,a,b in rows for q in (a,b) if q is not None]),
        synthetic_phase_sign=fixture, disjoint_pairs_from_same_acquisition=True,whole_population_metrics=None,
        vessel_identity_confirmed=False,formal_confirmation_scored=False)
    put("audit.json",outcome)
    print(json.dumps(metrics,sort_keys=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ordinary_historical_raw_cache",type=Path)
    p.add_argument("ordinary_two_historical_geometries",type=Path)
    a=p.parse_args()
    main(a.ordinary_historical_raw_cache,a.ordinary_two_historical_geometries)
