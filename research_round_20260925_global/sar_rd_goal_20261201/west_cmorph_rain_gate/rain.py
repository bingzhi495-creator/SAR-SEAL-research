"""Read public CMORPH rain rates and replay frozen West early/late candidate counts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import requests

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
HOST="https://noaa-cdr-precip-cmorph-pds.s3.amazonaws.com"
ARMS=("current","before_3h","after_3h","previous_half","east_80km")
CAP=4 << 20
TOTAL=52 << 20
OFFSETS=(0,-10800,10800,-1800,0)


def product_clock(product,day):
    clock=re.findall(r"(?<=_)20\d{6}T\d{6}(?=_)",product)
    assert len(clock)==2 and all(t[:8]==day for t in clock)
    start,stop = (datetime.strptime(t,"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for t in clock)
    if not 10 < (stop-start).total_seconds() < 125:
        raise ValueError("Unexpected SAR sensing interval")
    return start+(stop-start)/2


def asset(instant):
    tag=instant.strftime("%Y%m%d%H")
    return f"{HOST}/data/30min/8km/{instant:%Y/%m/%d}/CMORPH_V1.0_ADJ_8km-30min_{tag}.nc"


def remote(url):
    for attempt in range(2):
        try:
            got=requests.get(url,stream=True,timeout=(12,24),allow_redirects=False)
        except requests.exceptions.ConnectionError:
            if attempt:
                raise
            continue
        break
    with got as reply:
        if reply.status_code!=200:
            raise RuntimeError(f"Unexpected official weather asset HTTP status {reply.status_code}")
        length=int(reply.headers["Content-Length"])
        if not 0<length<=CAP:
            raise ValueError("Weather asset exceeds the bounded input")
        payload=reply.raw.read(length)
        if len(payload)!=length or not payload.startswith(b"\x89HDF\r\n\x1a\n"):
            raise ValueError("Incomplete official NetCDF4 object")
        receive={"url":url,"bytes":length,"sha256":sha256(payload).hexdigest(),
                 "etag":reply.headers.get("ETag"),"last_modified":reply.headers.get("Last-Modified")}
    return payload,receive


def grid_index(bounds, query):
    ordered=np.searchsorted(bounds[:,1],query,side="right")
    picked=np.clip(ordered,0,len(bounds)-1)
    good=(query>=bounds[picked,0])&(query<bounds[picked,1])&(picked==ordered)
    return picked,good


def decode(payload,instant,latlon):
    import h5py
    with h5py.File(BytesIO(payload),"r") as source:
        lat,lon=source["lat_bounds"][:],source["lon_bounds"][:]
        if lat.shape!=(1649,2) or lon.shape!=(4948,2):
            raise ValueError("Unexpected native grid shape")
        assert (np.diff(lat[:,0])>0).all() and (np.diff(lon[:,0])>0).all()
        utc=int(instant.timestamp())
        bounds=source["time_bounds"][:]
        assert source["time"].attrs["units"].startswith(b"seconds since 1970")
        band,=np.flatnonzero((utc>=bounds[:,0])&(utc<=bounds[:,1]))
        assert bounds[band,1]-bounds[band,0]==1799
        rr,in_lat=grid_index(lat,latlon[:,0])
        cc,in_lon=grid_index(lon,latlon[:,1]%360.)
        crop=in_lat&in_lon
        value=np.full(len(latlon),np.nan)
        chosen=source["cmorph"]
        rate=np.asarray(chosen.attrs["scale_factor"]).item()
        missing=np.asarray(chosen.attrs["missing_value"]).item()
        assert chosen.shape==(2,1649,4948) and chosen.attrs["units"]==b"mm/hr" and np.isclose(rate,.01)
        if crop.any():
            lo,hi=rr[crop].min(),rr[crop].max()+1
            a,b=cc[crop].min(),cc[crop].max()+1
            if hi-lo>120 or b-a>120:
                raise ValueError("Weather requests should remain regional")
            area=chosen[band,lo:hi,a:b]
            raw=area[rr[crop]-lo,cc[crop]-a]
            value[crop]=np.where((raw>=0)&(raw!=missing),np.round(raw.astype(float)*rate,2),np.nan)
    return value,[datetime.fromtimestamp(t,timezone.utc).isoformat() for t in bounds[band].tolist()]


def query(data,project,day,r,early_paths):
    from early_reference import inverse_utm
    from source_candidates import candidates

    source=r.engine.audit.read(project/early_paths.get(day,"later_acquisitions/"+day+"/reference.json"))
    product=source["product"]
    clock=product_clock(product,day)
    scopes=("full",) if day in r.wind["EARLY"] else tuple(r.engine.SCOPES)
    registered={s:candidates(data,project,day,s) for s in scopes}
    zones={s:x[1] for s,x in registered.items()}
    assert len(set(zones.values()))==1
    zone=zones["full"]
    active={s:np.flatnonzero(x[0][:,0]>=r.CUT) for s,x in registered.items()}
    shapes=[len(active[s]) for s in scopes]
    xy=[]
    for s in scopes:
        calls,_,origin=registered[s]
        c=calls[active[s]]
        xy.append(origin+20*np.column_stack((c[:,2]+.5,-c[:,1]-.5)))
    center,inverse=np.unique(np.vstack(xy),axis=0,return_inverse=True)
    ll=inverse_utm(center,zone)
    east=inverse_utm(center+np.array([80000.,0.]),zone)
    instants={k:clock+timedelta(seconds=seconds) for k,seconds in zip(ARMS,OFFSETS,strict=True)}
    urls=tuple(sorted({asset(t) for t in instants.values()}))
    with ThreadPoolExecutor(max_workers=4) as executor:
        assets=dict(zip(urls,executor.map(remote,urls),strict=True))
    rain,requested={},{ }
    for name,t in instants.items():
        rain[name],requested[name]=decode(assets[asset(t)][0],t,east if name=="east_80km" else ll)
    size=sum(a[1]["bytes"] for a in assets.values())
    all_rates=np.column_stack([rain[k] for k in ARMS])
    common=np.isfinite(all_rates).all(axis=1)
    by_scope={}
    by_coverage={}
    begin=0
    for s,stop in zip(scopes,np.cumsum(shapes),strict=True):
        i=inverse[begin:stop]
        selected=all_rates[i]
        valid=common[i]
        x,_,origin=registered[s]
        by_scope[s]=(x,active[s],selected,valid,origin)
        by_coverage[s]={"original_high":len(i),"common_all":int(valid.sum()),"by_arm":{}}
        for j,k in enumerate(ARMS):
            rain=selected[valid,j]
            by_coverage[s]["by_arm"][k]={"rain_positive":int((rain>0).sum()),
                "rain_at_least_1mm_h":int((rain>=1).sum()),"rain_at_least_5mm_h":int((rain>=5).sum()),
                "rain_mm_h_q50_q90_max":np.quantile(rain,[.5,.9,1.]).tolist() if len(rain) else None}
        begin=stop
    print(day,by_coverage["full"],flush=True)
    full_calls,_,full_origin=registered["full"]
    all_ll=inverse_utm(full_origin+20*np.column_stack((full_calls[:,2]+.5,-full_calls[:,1]-.5)),zone)
    total_rain,_=decode(assets[asset(clock)][0],clock,all_ll)
    full_coverage={"fixed_proposals":len(all_ll),"in_weather_grid":int(np.isfinite(total_rain).sum()),
                   "rain_positive":int((total_rain>0).sum()),"rain_at_least_1mm_h":int((total_rain>=1).sum())}
    return by_scope,{"acquired_product":product,"sar_utc_mid":clock.isoformat(),"full_proposal_diagnostic":full_coverage,"intervals":requested,
                     "weather_assets":[v[1] for v in assets.values()],"bytes":size,"coverage":by_coverage}


def exposure(calls, idx, measured, ready, origin, data, project, day, r):
    """Record identity counts only for already sampled high scores."""
    e=r.engine
    graph=e.scene_for(calls,e.audit.references(project,data,day,origin)["full"],origin)
    complete=np.zeros(len(calls),bool)
    complete[idx]=ready&(measured[:,0]>0.)
    history=~e.two_dates(project,graph.positions[idx])
    counts={}
    for name,select in (("raw",idx),("catalogue",idx[history])):
        kinds=[role for _,role,_,i in graph.mark(calls[select]) if complete[i]]
        counts[name]={role:kinds.count(role) for role in sorted(set(kinds))}
    return counts


def frame(data,project,day,scope,shot,r):
    calls,ix,rates,support,origin=shot
    engine=r.engine
    if day in r.wind["EARLY"]:
        refs,grid=engine.references(project,data,day)
        graph,_=engine.scene(calls,engine.sphere(calls,grid),refs)
    else:
        refs=engine.audit.references(project,data,day,origin)[scope]
        graph=engine.scene_for(calls,refs,origin)
    eligible=~engine.two_dates(project,graph.positions[ix])
    scaled=np.zeros_like(rates)
    scaled[support]=np.clip(np.log1p(rates[support])/np.log(11.),0.,1.)
    rain={k:scaled[:,j] for j,k in enumerate(ARMS)}
    return calls[ix],graph,rain,eligible


def run(data,project,output):
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    from early_reference import SCENE_FILES
    kernel=runpy.run_path(str(PUBLIC/"west_support_boundary_topology/topology.py"))
    kernel["calibrate"].__globals__["ARMS"]=ARMS
    e=r.engine
    early,measurement={},{ }
    for day in r.wind["EARLY"]:
        early[day],measurement[day]=query(data,project,day,r,SCENE_FILES)
    measured_bytes=sum(x["bytes"] for x in measurement.values())
    assert measured_bytes<TOTAL
    e.save(output/"july_weather.json",{"late_identity_read":False,"by_day":measurement.copy()})
    ea={d:frame(data,project,d,"full",x["full"],r) for d,x in early.items()}
    lock=kernel["calibrate"](r,ea)
    path=output/"lock.json"
    e.save(path,{"weather_read_sha256":sha256((output/"july_weather.json").read_bytes()).hexdigest(),
                 "calibration":lock,"late_identity_read_before_lock":False})
    fingerprint=sha256(path.read_bytes()).hexdigest()
    print("July lock",fingerprint,{k:{a:x["selected"]["width"] for a,x in v["arms"].items()}
                                    for k,v in lock.items()},flush=True)
    later={}
    for day in r.wind["LATE"]:
        later[day],measurement[day]=query(data,project,day,r,SCENE_FILES)
        measured_bytes+=measurement[day]["bytes"]
        assert measured_bytes<=TOTAL
    for day,record in later.items():
        measurement[day]["current_rain_high_roles"]=exposure(*record["full"],data,project,day,r)
    results={}
    for scope,(area,n) in e.SCOPES.items():
        cases={d:frame(data,project,d,scope,x[scope],r) for d,x in later.items()}
        results[scope]=kernel["score"](r,lock,cases,scope,n,area)
        print(scope,{k:{a:(v["points_and_high_cut"]["high"]["tp"],v["points_and_high_cut"]["high"]["fp"])
                        for a,v in c["arms"].items()} for k,c in results[scope].items()},flush=True)
    e.save(output/"results.json",{"july_lock_sha256":fingerprint,"observations":measurement,
            "total_public_observation_bytes":measured_bytes,"scopes":results,"formal_confirmation_scored":False})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    cli.add_argument("--out",type=Path,default=HERE)
    args=cli.parse_args()
    sys.path[:0]=[str(args.project/n) for n in ("tools_local","power_rd_projection","")]
    sys.path.insert(0,str(PUBLIC/"west_grd_novelty"))
    run(args.data,args.project,args.out)
