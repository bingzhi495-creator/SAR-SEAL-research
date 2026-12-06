"""Sample public seafloor relief on the already frozen ordinary West Africa replay."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch
from urllib.parse import quote

import numpy as np
from pyproj import Transformer
import requests
from scipy.io import netcdf_file


HERE = Path(__file__).resolve().parent
URL = "https://oceanwatch.pifsc.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.nc"
SHIFTS = np.array([[0.,0.],[1000.,0.],[-1000.,0.]])
NAMES = ("native","east","west")
CUTS = (-25,-50,-100,-200)
ROLES = ("tp","explicit_nonship","unmatched","duplicate","ignored")
CAP = 16*1024**2


def layers(value):
    result = np.full(value.shape,-1,dtype=int)
    selected = np.isfinite(value)
    result[selected] = np.digitize(-value[selected],(0,25,50,100,200),right=True)
    return result


def registered_rule(data, valid, branch, elevation):
    return valid & np.isfinite(data).all(axis=1) & (data[:,branch]>=elevation)


def join_request(q):
    request = URL+"?"+quote(q,safe="():")
    for attempt in range(3):
        try:
            with requests.get(request,headers={"Accept-Encoding":"identity"},auth=lambda r:r,
                              stream=True,timeout=(8,35)) as response:
                response.raise_for_status()
                raw = response.raw.read(CAP+1,decode_content=True)
            break
        except requests.RequestException:
            if attempt==2:
                raise
            sleep(attempt+1)
    if len(raw)>CAP or raw[:4]!=b"CDF\x01":
        raise ValueError("Unexpected official netCDF subset bytes")
    return raw


def depth(xy, zone):
    geo = Transformer.from_crs(32600+zone,4326,always_xy=True)
    flat = xy.reshape(-1,2)
    lon,lat = map(np.asarray,geo.transform(*flat.T))
    bounds = [(float(np.floor(x.min()*100)/100-.01),float(np.ceil(x.max()*100)/100+.01))
              for x in (lat,lon)]
    if any((b-a)*240>1398 for a,b in bounds):
        raise ValueError("Surpassed the registered one-region depth cap")
    query = "z"+"".join(f"[({a:.3f}):1:({b:.3f})]" for a,b in bounds)
    raw = join_request(query)
    with netcdf_file(BytesIO(raw),mmap=False) as data:
        z = data.variables["z"][:].copy()
        row = data.variables["latitude"][:].copy()
        column = data.variables["longitude"][:].copy()
    if (z.shape!=(len(row),len(column)) or any(not np.allclose(np.diff(a),1/240)
                                                 for a in (row,column))):
        raise ValueError("Unexpected NOAA survey grid extension or interval")
    ri,ci = (np.rint((sample-centers[0])*240).astype(int)
             for sample,centers in ((lat,row),(lon,column)))
    if np.any((ri<0)|(ri>=len(row))|(ci<0)|(ci>=len(column))):
        raise ValueError("Depth query does not enclose every candidate")
    value = z[ri,ci].reshape(xy.shape[:-1])
    valid = np.isfinite(value)&(value>-12000)&(value<9000)
    info = dict(source=URL,grid_shape=list(z.shape),body_bytes=len(raw),byte_sha256=sha256(raw).hexdigest(),
                cells=int(z.size),spacing_arcsec=15,grid_range=[float(np.nanmin(z)),float(np.nanmax(z))])
    return np.where(valid,value,np.nan),info


def save(path, obj):
    path.write_bytes((json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))


def classify_records(data, role, strict, outside):
    all_bands = {}
    for group,scope in dict(native=np.ones(len(data),dtype=bool),common=strict,
                            outside_facility_common=strict&outside,
                            outside_facility_native=outside).items():
        bands = layers(data)
        cols = (0,) if "native" in group else range(3)
        all_bands[group] = {NAMES[i]:{r: dict(Counter(str(n) for n in bands[scope & (role==r),i]))
                                     for r in ROLES} for i in cols}
    return all_bands


def run(project,data,release,destination):
    parent = runpy.run_path(str(release/"west_residual_coherence/study.py"))
    release_fn = runpy.run_path(str(release/"west_coherence_support_release/study.py"))
    geometry_path = release/"west_grd_novelty/source_candidates.py"
    old_run = parent["run"]

    def measured(folder, phase, rank, frames, cut, n, area, receipt):
        early = phase=="calibration"
        api = rank.engine.earlier_score
        idx = "lock.json" if early else "results.json"
        known = parent["read"](release/"west_coherence_support_release"/idx)
        expected = known["points"]["released_true"]
        current, all_trials, day_checks = {}, {}, {}
        for day, graph, calls, kept, ids, curve, east_inside, reject in frames:
            _, rules = release_fn["extended_masks"](curve,east_inside)
            flags = np.zeros(len(calls),dtype=bool)
            flags[ids] = reject["long_coh"] | rules["released_true"]
            selected = np.flatnonzero(kept & ~flags)
            current[day] = graph.mark(calls[selected])
            labels = {row[3]:row[1] for row in current[day]}
            role = np.asarray([labels[int(k)] for k in selected])
            _,zone,origin = cache["geometry"](data,project,day,"full")
            xy = origin+20*(calls[selected,1:][:,::-1]+.5)*[1.,-1.]
            catalog = cache["catalogue"]
            support = catalog["Support"](data,day,origin)
            places = xy[:,None,:]+SHIFTS
            search = support.contains(support.cells(places),"full").all(axis=1)
            assert search.size==len(selected)
            facilities, count = cache["facility"](catalog,rank,project,data,day,calls[selected])
            outside = ~facilities["site50"]
            value, network = depth(places,zone)
            common = search & np.isfinite(value).all(axis=1)
            day_checks[day] = dict(facility_count=count, grid=network,
                total=parent["roles"](current[day]),search_all_three_by_role=dict(Counter(role[search].tolist())),
                outside_facility_by_role=dict(Counter(role[outside].tolist())),
                layers=classify_records(value,role,common,outside))
            all_trials[day] = graph, calls[selected], value, common&outside
        baseline = api.snapshot(rank.engine.rank_inputs(current),cut,n,area)
        if baseline!=expected:
            raise ValueError("Rebuilt released-coherence point differs from the published reference")
        stats = {}
        for i,key in enumerate(NAMES):
            statistics = []
            for threshold in CUTS:
                predictions = {d: g.mark(call[~registered_rule(v,ok,i,threshold)])
                               for d,(g,call,v,ok) in all_trials.items()}
                losses = {d:parent["compare"](current[d],a) for d,a in predictions.items()}
                point = api.snapshot(rank.engine.rank_inputs(predictions),cut,n,area)
                statistics.append(dict(depth_cut_m=threshold,point=point,identity_loss=losses))
            stats[key] = statistics
        selected = {}
        lock = folder/"bath_lock.json"
        if early:
            for arm, trials in stats.items():
                possible = [(x["point"]["fp"],x["point"]["breakdown"].get("explicit_nonship",0),
                             -x["depth_cut_m"],i) for i,x in enumerate(trials)
                            if x["point"]["fp"]<baseline["fp"]
                            and x["point"]["breakdown"].get("explicit_nonship",0)<baseline["breakdown"].get("explicit_nonship",0)
                            and not any(z["lost"] for z in x["identity_loss"].values())]
                selected[arm] = min(possible)[-1] if possible else None
        else:
            selected = parent["read"](lock)["selected"]
        frozen = {arm: baseline if k is None else stats[arm][k]["point"] for arm,k in selected.items()}
        network = sum(q["grid"]["body_bytes"] for q in day_checks.values())
        record = dict(baseline=baseline,selected=selected,by_day=day_checks,phase=phase,threshold_diagnostic=stats,
                      frozen=frozen,depth_network_bytes=network,formal_scored_km2=0)
        if not early:
            record["lock_sha256"] = sha256(lock.read_bytes()).hexdigest()
        save(folder/("bath_"+idx),record)
        print(phase,network,{k:(p["tp"],p["fp"]) for k,p in frozen.items()},flush=True)

    inherited_path = runpy.run_path
    cache = {}
    def load(path):
        f = Path(path)
        if f.name=="study.py" and f.parent.name=="west_residual_coherence":
            def inner(project,data,folder,downstream=None):
                def observe(*args):
                    downstream(*args)
                    measured(folder,*args)
                old_run(project,data,folder,downstream=observe)
                for idx in ("lock.json","results.json"):
                    save(destination/idx,parent["read"](folder/("bath_"+idx)))
            return {**parent,"run":inner}
        item = inherited_path(path)
        if f==geometry_path:
            cache["geometry"] = item["candidates"]
        if f.name=="facility.py" and f.parent.name=="west_residual_reference_subtypes":
            read_json = item["read_json"]
            def bounded(url,params):
                for attempt in range(4):
                    try:
                        return read_json(url,params)
                    except requests.RequestException:
                        if attempt==3:
                            raise
                        sleep(attempt+1)
            item["read_json"] = bounded
            item["measure_sites"].__globals__["read_json"] = bounded
            cache["facility"] = item["measure_sites"]
        if f.name=="catalog.py" and f.parent.name=="west_facility_conditional":
            cache["catalogue"] = item
        return item

    with TemporaryDirectory(prefix="west_bathyscope_gen_",dir=data) as inherited, patch.object(runpy,"run_path",load):
        release_fn["run"](project,data,Path(inherited))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("project","data","release","destination"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    run(args.project,args.data,args.release,args.destination)
