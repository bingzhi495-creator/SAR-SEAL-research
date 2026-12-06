"""Compare fixed detection geolocation on the ordinary Norway acquisition."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
OLD = PARENT/"norway_06685c_blind_OS_CFAR"
N=64
SCALE=250
SPEED=(-2.,0.,2.)
RADII=(120,200,240)
POINTS=np.stack(np.meshgrid(np.arange(25,250,50),np.arange(25,250,50)),axis=-1).reshape(-1,2)


def residual_winners(observed_range, observed_freq, modeled_range, modeled_freq, velocity_bins):
    out=[]
    for speed in SPEED:
        folded=(observed_freq-modeled_freq-speed*velocity_bins+N/2)%N-N/2
        distance=(observed_range-modeled_range)**2+folded**2
        i=int(np.argmin(distance))
        out.append((i,float(distance[i])))
    return tuple(out)


def filehash(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(name,value):
    body=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    path=HERE/name
    if path.exists():
        if path.read_bytes()!=body:
            raise ValueError("Replayed results changed: "+name)
    else:
        with path.open("xb") as stream:
            stream.write(body)
    return filehash(path)


def verify_scores(path, replay):
    first = read(path)
    replay = json.loads(json.dumps(replay, allow_nan=False))
    field = "public_AIS_receipt"
    if set(first) != set(replay):
        raise ValueError("Replayed score fields changed")
    changed = [key for key in first if first[key] != replay[key]]
    for key in changed:
        if key != field or {k: v for k, v in first[key].items() if k not in {"sha256", "bytes"}} != {
            k: v for k, v in replay[key].items() if k not in {"sha256", "bytes"}
        }:
            raise ValueError("Replayed score changed: " + key)
    return {
        "changed_top_level_fields": changed,
        "ais_receipts": {"first": first[field], "replay": replay[field]},
        "first_result_sha256": filehash(path),
    }

def peak_key(row):
    return tuple(int(x) for x in row[1:5])


def model_paths(blind, ret, eligible, box_by_cell, data, geometry):
    bins_by_window=defaultdict(list)
    for r in ret:
        bins_by_window[r[1],r[2]].append(r)
    inversion={}
    selected={}
    st=blind["S"]
    core=blind["CORE"]
    steps=blind["P"]["INVERSE"]
    prod=data["production"]
    vel=2*prod["carrier"]/blind["C"]
    for (g,start),rows in bins_by_window.items():
        timing=geometry[g]["aperture"][0]
        origin=geometry[g]["aperture"][-1][0 if g==30 else 1]
        header=data["packets"][g][0]
        def alternatives(row):
            raw=eligible[peak_key(row)]
            cells=np.floor(np.asarray([x[-2:] for x in raw])/SCALE).astype(int)
            return cells,np.asarray([box_by_cell[g,start,tuple(c)] for c in cells])
        groups=[alternatives(row) for row in rows]
        cells=np.unique(np.concatenate([x[0] for x in groups]),axis=0)
        index={tuple(c):i for i,c in enumerate(cells)}
        subpoints=cells[:,None,:]*SCALE+POINTS[None]
        long,lat=steps.transform(*subpoints.reshape(-1,2).T)
        z=core["altitude"](geometry[g]["heights"],long,lat)
        xyz=st.GEO.xyz(long,lat,z)
        physical={}
        for clock, full in enumerate(timing):
            t=full[start:start+N]
            centered=t-t.mean()
            ranges,_=st.GEO.two_way(prod["orbit"],xyz,t)
            rng=((ranges[:,N//2]-origin)*(2*st.FS/blind["C"])).reshape(len(cells),-1)
            freq=(((-vel*(ranges@centered)/(centered@centered))*header["pri"]+.5)*N).reshape(len(cells),-1)
            physical[clock]=rng,freq
        for row,(choices,boxes) in zip(rows,groups,strict=True):
            k=peak_key(row)
            mid=(boxes[:,::2]+boxes[:,1::2])/2
            width=np.maximum((boxes[:,1::2]-boxes[:,::2])/2,1.)
            df=(row[3]-mid[:,1]+N/2)%N-N/2
            diff=np.column_stack((row[4]-mid[:,0],df))/width
            selected[k]=choices[np.argmin((diff**2).sum(axis=1))]*SCALE+SCALE/2
            take=np.asarray([index[tuple(c)] for c in choices])
            pp=subpoints[take].reshape(-1,2)
            inversion[k]={}
            for clock,(rng,freq) in physical.items():
                scored=residual_winners(row[4],row[3],rng[take].ravel(),freq[take].ravel(),
                                        vel*header["pri"]*N)
                for v,(j,cost) in zip(SPEED,scored,strict=True):
                    inversion[k][f"{clock}/{v}"]=[pp[j],cost]
    return selected,inversion


def match(distances,civ):
    out={}
    for rad in RADII:
        ij,jj=linear_sum_assignment(np.where(distances<=rad,distances,1_000_000))
        ok=distances[ij,jj]<=rad
        d=distances[ij[ok],jj[ok]]
        u=distances[ij[ok & (jj==civ)],civ]
        out[rad]=dict(known_keys_matched=int(ok.sum()),
               distance_min_max_m=[float(d.min()),float(d.max())] if len(d) else None,
               verified_civil_distance_m=float(u[0]) if len(u) else None)
    return out


def run(raw,ordinary_domain,verify=False):
    from pyproj import Geod
    civil=runpy.run_path(str(PARENT/"norway_06685c_verified_civil_match"/"match_civil.py"))
    blind=civil["BLIND"]
    baseblind=read(OLD/"blind.json")
    plan=read(OLD/"prelock.json")
    historical=read(OLD/"audit.json")
    assert raw.resolve().name=="private" and raw.resolve().parent.name=="norway_rd_search"
    data,geometry,_,area_digest=blind["geometry"]()
    assert area_digest==plan["base_area_audit_sha256"]
    raw_alerts=[]
    boxes={}
    domains={}
    receipt={}
    for g in blind["G"]:
        geom=geometry[g]
        prod=data["production"]
        header=data["packets"][g][0]
        sizes,_=blind["inventory"](g)
        values,proof=blind["range_data"](raw,g,header,sizes)
        keys,_,starts,_,_=blind["lock_windows"](geom,prod)
        frames=iter(np.unique(starts))
        rect=blind["rectangles"]
        def capture(*a,**k):
            out=rect(*a,**k)
            s=next(frames)
            coords=keys[starts==s]
            boxes.update({(g,s,tuple(c)):v for c,v in zip(coords,out,strict=True)})
            return out
        with patch.dict(blind["detect_group"].__globals__,{"rectangles":capture}):
            alerts,domains[g],stats=blind["detect_group"](g,geom,prod,header,values)
        del values
        prior=baseblind["public_group_physics_and_source"][str(g)]
        assert stats==prior["scan"] and proof["ordered_group_sha256"]==prior["source"]["ordered_group_sha256"]
        receipt[g]=dict(objects=proof["number_tiles"],bytes=proof["cached_echo_bytes"],
                        ordered_group_sha256=proof["ordered_group_sha256"])
        raw_alerts.extend(alerts)
        print(f"Group {g} native detections reproduced",flush=True)
    retained,count=blind["dedup"](raw_alerts)
    aa=sha256(np.asarray(retained,dtype="<f8").tobytes()).hexdigest()
    assert count==baseblind["dedup"] and aa==baseblind["anonymous_blind_alert_commitment"]
    assert len(set.union(*domains.values()))==plan["area_cells_union"]
    peak_cells=defaultdict(list)
    for row in raw_alerts:
        peak_cells[peak_key(row)].append(row)
    by_peak, fits=model_paths(blind,retained,peak_cells,boxes,data,geometry)
    locations={"inherited":np.asarray([r[-2:] for r in retained])}
    k=[peak_key(r) for r in retained]
    locations["range_freq_centroid"]=np.asarray([by_peak[i] for i in k])
    locations.update({name:np.asarray([fits[i][name][0] for i in k]) for name in fits[k[0]]})
    locked=save("location_lock.json",dict(original_commitment=aa,scope_km2=plan["area_km2"],
             source_objects=receipt,original_true_references_read=False,alert_count=len(retained),
             ground_position_digests={name:sha256(x.astype("<f8").tobytes()).hexdigest()
                                      for name,x in locations.items()},
             original_distinct_ground_cells_per_peak=Counter(len(peak_cells[i]) for i in k),
             protocol_sha256=filehash(HERE/"PROTOCOL_ZH.md")))
    print("Ground location lock before AIS",locked,flush=True)
    m=blind["M"]
    old_area,extent,_=m["old_regions"](ordinary_domain)
    track,transport=blind["retry"](m["acquire"],extent)
    _,keys=m["historic_keys"](track,old_area,data["packets"])
    registry=civil["REGISTRY"]
    seats=registry["admissible"](track,geometry,keys)
    order=tuple(sorted(set.union(*seats.values())))
    assert len(order)==4
    _,row=registry["read_route"](registry["ROUTES"]["historic_static_registry"],set(order))
    confirmed=civil["civil_keys"](row,order)
    assert len(confirmed)==1
    civil_index=order.index(next(iter(confirmed)))
    origin=np.full((len(retained),len(order),2),np.nan)
    for i,r in enumerate(retained):
        g,start=r[1:3]
        span=geometry[g]["times"]
        utc=np.mean(span[[start,start+63]])
        for j,key in enumerate(order):
            if key in seats[g] and (record:=m["interpolated"](track[key],utc,30.)) is not None:
                origin[i,j]=record[0]
    prior_dist=np.linalg.norm(locations["inherited"][:,None]-origin,axis=2)
    prior_dist=np.where(np.isfinite(prior_dist),prior_dist,np.inf)
    past=match(prior_dist,civil_index)
    exact=historical["anonymous_results"]["prespecified_distances"]
    for r,v in past.items():
        assert v["known_keys_matched"]==exact[str(r)]["known_keys_matched"]
        if v["distance_min_max_m"]:
            np.testing.assert_allclose(v["distance_min_max_m"],exact[str(r)]["ground_distance_min_max_m"],
                                       rtol=0,atol=1e-6)
    geod=Geod(ellps="WGS84")
    inv=blind["P"]["INVERSE"]
    observed=np.isfinite(origin[...,0])
    target=inv.transform(origin[...,0][observed],origin[...,1][observed])
    answer={}
    for name,loc in locations.items():
        here=np.broadcast_to(loc[:,None],origin.shape)
        src=inv.transform(here[...,0][observed],here[...,1][observed])
        real=np.full(observed.shape,np.inf)
        real[observed]=geod.inv(*src,*target)[2]
        answer[name]=match(real,civil_index)
    final=dict(lock_sha256=locked,official_prior_projection_matches=past,geodetic_matches=answer,
            one_to_one_AIS_reference_count=len(order),matched_civil_registry_count=len(confirmed),
            public_AIS_receipt=transport, formal_confirmation_scored=False,
            candidate_positions_or_AIS_identities_persisted=False)
    if verify:
        print(json.dumps(verify_scores(HERE/"result.json",final)),flush=True)
    else:
        save("result.json",final)
    print(json.dumps({k:{r:v["known_keys_matched"] for r,v in a.items()} for k,a in answer.items()}),flush=True)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("raw",type=Path)
    ap.add_argument("domain",type=Path)
    ap.add_argument("--verify",action="store_true",help="compare saved scores and allow changes in AIS response byte count and hash")
    args=ap.parse_args()
    run(args.raw,args.domain,args.verify)
