"""Independently target the fixed public AIS geometry before obtaining actual echoes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import requests
from urllib3.exceptions import HTTPError
from zstandard import ZstdDecompressor

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
MEMBER=BASE/"norway_06685c_ais_grid_membership"
AREA=BASE/"norway_06685c_focused_clock_water"
with patch.object(sys,"path",[str(MEMBER),*sys.path]):
    M=runpy.run_path(str(MEMBER/"match.py"))
src=M["src"]
C=src.C
SCALE=250
NUM=64
RANGE_OFFS=(-96,-64,-32,0,32,64,96)
DOPPLER_OFFS=(-24,-16,-8,0,8,16,24)
NULL=tuple((a,b) for a,b in product(RANGE_OFFS,DOPPLER_OFFS) if (a,b)!=(0,0))
KERNEL=(8,2)
SNR_GATE=8.
CAP_PER_OBJECT=340000


def transient_retry(fn,*args,**kwargs):
    for attempt in range(3):
        try:
            return fn(*args,**kwargs)
        except (HTTPError, requests.RequestException, TimeoutError):
            if attempt==2:
                raise
        except RuntimeError as error:
            diagnostic=str(error)
            if attempt==2 or not (diagnostic.startswith("Bounded public read failed:")
                                    or diagnostic.endswith("did not return public HTTP 200: None")):
                raise


def geometry_retry():
    original=src.packets
    with patch.object(src,"packets",lambda g:transient_retry(original,g)):
        return M["lock_geometry"]()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compact(x):
    return np.quantile(np.asarray(x),[0.,.5,1.]).tolist() if len(x) else None


def trajectory(points,middle,geo):
    before=[t for t in points if t<=middle]
    after=[t for t in points if t>=middle]
    if not before or not after:
        raise ValueError("Expected full reference point bracket")
    a,b=max(before),min(after)
    if not a<b or len(points[a])!=1 or len(points[b])!=1 or max(middle-a,b-middle)>30:
        raise ValueError("Unexpected unavailable AIS linear velocity")
    lo,hi=np.array(next(iter(points[a]))),np.array(next(iter(points[b])))
    core=M["STUDY"]["CORE"]
    def moving(t,h):
        ll=lo+((np.asarray(t)-a)/(b-a))[...,None]*(hi-lo)
        return src.GEO.xyz(*np.moveaxis(ll,-1,0),core["altitude"](geo["heights"],*ll.T)+h)
    def stopped(t,h):
        return np.broadcast_to(moving(np.array([middle]),h)[0],(len(t),3))
    return moving,stopped,b-a


def path(orbit,scatter,tx,h):
    send=orbit(tx)
    bounce=tx+np.linalg.norm(scatter(tx,h)-send,axis=1)/C
    for _ in range(5):
        target=scatter(bounce,h)
        first=np.linalg.norm(target-send,axis=1)
        bounce=tx+first/C
    arrive=bounce+first/C
    for _ in range(5):
        second=np.linalg.norm(target-orbit(arrive),axis=1)
        arrive=bounce+second/C
    with np.errstate(invalid="raise"):
        check=abs(arrive-bounce-second/C).max()
    if check>1e-12:
        raise ValueError("Moving light-time numeric closure failed")
    return (first+second)/2


def predict(orb,track,tx,h,carrier,range_origin,pri):
    r=path(orb,track,tx,h)
    delta=tx-tx.mean()
    hy=(-2*carrier/C)*(r@delta)/(delta@delta)
    bins=(r-range_origin)*2*src.FS/C
    prf=1/pri
    row=lambda hz:int(np.rint((hz/prf+.5)*NUM))%NUM
    if row(hy)!=row(hy-prf) or row(hy)!=row(hy+prf):
        raise ValueError("Unexpected native integer ambiguity look-up")
    return dict(col=int(np.rint(bins.mean())),row=row(hy),opposite_row=row(-hy),
                f_of_hz=float(hy),range_migration_sample=float(np.ptp(bins)))


def prelock(data,track,keys,geo,old_member):
    answers=[]
    chosen={g:set() for g in src.GROUPS}
    for g in src.GROUPS:
        h,t,_,_=data["packets"][g]
        win=geo[g]
        valid=win["cells"][SCALE]["focus_6_shared"]
        mid=float(np.mean(t[[0,-1]]))
        prod=data["production"]
        origin=win["aperture"][-1][0 if g==30 else 1]
        for k in keys:
            pts=track[k]
            pos=M["interpolated"](pts,mid,30.)
            if pos is None:
                continue
            cell=M["cell_at"](pos[0],SCALE)
            if cell not in valid:
                continue
            a,m,b=M["fixed_cell_times"](cell,SCALE,win)
            test=[M["interpolated"](pts,t_,30.) for t_ in (a,m,b)]
            if any(z is None or M["cell_at"](z[0],SCALE)!=cell for z in test):
                continue
            start=int(np.searchsorted(t,a))
            if start not in M["STUDY"]["STARTS"] or t[start]!=a or t[start+63]!=b:
                raise ValueError("Selected response aperture disagrees with original study")
            tx=t[start:start+NUM]-h["rank"]*h["pri"]
            mov,stat,span=trajectory(pts,m,win)
            base=(win["orbit"],)
            ctl=lambda tar,t0,hg:predict(*base,tar,t0,hg,prod["carrier"],origin,h["pri"])
            primary=ctl(mov,tx,0.)
            fixed=ctl(stat,tx,0.)
            alt=[ctl(mov,tx-h["swst"],0.),ctl(mov,tx,5.),ctl(mov,tx,15.)]
            centres=[primary["col"],fixed["col"],*[x["col"] for x in alt]]
            first= min(centres)-max(RANGE_OFFS)-KERNEL[0]
            stop= max(centres)+max(RANGE_OFFS)+KERNEL[0]+1
            sz=round(src.FS*h["tx_pulse_length"])
            if first<0 or stop-1>23684-sz:
                raise ValueError("Registered equal comparison family leaves full native range")
            x0,x1=first//1481,(stop+sz-2)//1481
            yr=tuple(range(start//89,(start+NUM-1)//89+1))
            xr=tuple(range(x0,x1+1))
            chosen[g].update(product(yr,xr))
            answers.append((g,k,start,yr,xr,primary,fixed,alt,span))
    count={g:sum(1 for q in answers if q[0]==g) for g in src.GROUPS}
    archived=old_member["nominal_membership_only"]["250"]["30"]["by_group"]
    if count!={g:archived[str(g)]["actual_window_same_cell_member"] for g in src.GROUPS} or len({x[1] for x in answers})!=4:
        raise ValueError("Preselected actual response encounters differ from the registered AIS join")
    if sum(map(len,chosen.values()))>40:
        raise ValueError("Requested original echo blocks exceed the declared bounded plan")
    rawlist=json.dumps([(g,sorted(q)) for g,q in chosen.items()],separators=(",",":"),sort_keys=True)
    return answers,chosen,dict(burst_encounters=count,unique_keys=4,planned_tile_counts={g:len(q) for g,q in chosen.items()},
                               measured_footprint_selection_loaded=False,
                               storage_plan_sha256=sha256(rawlist.encode()).hexdigest())


def read_wave(item):
    g,y,x=item
    url=src.ROOT+f"burst_{g}/echo/c/{y}/{x}"
    b,r=transient_retry(src.SOURCE.read,url,CAP_PER_OBJECT,class_="echo")
    data=ZstdDecompressor().decompress(b,max_output_size=89*1481*8)
    a=np.frombuffer(data,dtype="<c8").reshape(89,-1)[:,:min(1481,23684-x*1481)]
    if not np.isfinite(a).all() or not np.any(a):
        raise ValueError("Invalid actual echo source block")
    # The prelocked tile set is committed in aggregate, no track-local remote paths are retained.
    proof={k:v for k,v in r.items() if k not in ("url","query")}
    return item,a,proof


def iq_frame(tiles,g,start,yr,xr):
    b=np.vstack([np.hstack([tiles[(g,y,x)] for x in xr]) for y in yr])
    first=start-yr[0]*89
    return b[first:first+NUM]


def contrast(a,b):
    if a<=0 or not np.isfinite(a) or np.min(b)<=0 or not np.isfinite(b).all():
        raise ValueError("Physical probe or fixed control has invalid power")
    m=np.median(b)
    return dict(contrast_db=float(10*np.log10(a/m)),controls_not_lower=int(np.sum(b>=a))),10*np.log10(b/m)


def readout(q,tiles,headers):
    g,key,start,yr,xr,p,s,v,bracket=q
    iq=iq_frame(tiles,g,start,yr,xr)
    h=headers[g][0]
    samples=np.arange(round(src.FS*h["tx_pulse_length"]))/src.FS
    ref=np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*samples+.5*h["tx_ramp_rate"]*samples**2))/np.sqrt(len(samples))
    rc,rd,num=src.API["SWANSEA"]["compress"](iq,ref)
    w=abs(rd)**2
    offset=xr[0]*1481
    col,row=p["col"]-offset,p["row"]
    def pul(code):
        return w[code["row"],code["col"]-offset]
    def maximum(y,x):
        return w[np.ix_((y+np.arange(-KERNEL[1],KERNEL[1]+1))%NUM,
                         x+np.arange(-KERNEL[0],KERNEL[0]+1))].max()
    exact=np.array([w[(row+b)%NUM,col+a] for a,b in NULL])
    equal=np.array([maximum(row+b,col+a) for a,b in NULL])
    ce,nc=contrast(w[row,col],exact)
    mp,nm=contrast(maximum(row,col),equal)
    true=w[row,col]
    fdelta=p["f_of_hz"]-s["f_of_hz"]
    pri=h["pri"]
    frequency=p["f_of_hz"]+np.array([-1.,0.,1.])/pri
    phase=np.exp(-2j*np.pi*frequency[:,None]*np.arange(NUM)[None,:]*pri)
    projections=phase@(rc[:,col]*np.hanning(NUM))
    alias_norm=float(np.max(abs(projections-projections[1]))/max(abs(projections)))
    compare=dict(exact=ce,peak=mp,control_scores=(nc,nm),exact_moving_over_stationary_db=10*np.log10(true/pul(s)),
                 exact_moving_over_opposite_db=10*np.log10(true/w[p["opposite_row"],col]),
                 absolute_shift_hz=abs(fdelta),stationary_shares_integer_bin=p["row"]==s["row"] and p["col"]==s["col"],
                 opposite_shares_integer_bin=p["row"]==p["opposite_row"],radial_velocity_effect_alias_unresolved=True,
                 alternative_tx_bin_unchanged=(v[0]["row"],v[0]["col"])==(p["row"],p["col"]),
                 height_range_shift_abs_samples=[abs(x["col"]-p["col"]) for x in v[1:]],
                 range_migration_sample=p["range_migration_sample"],alias_direct_complex_relative_error=alias_norm,numerical=num,
                 received_iq_shape=list(iq.shape),rd_shape=list(w.shape))
    return g,key,compare


def summary(results):
    data=[x[2] for x in results]
    ans={}
    for typ,i in (("exact",0),("peak",1)):
        v=np.array([x[typ]["contrast_db"] for x in data])
        r=np.array([x[typ]["controls_not_lower"] for x in data])
        control=np.max(np.stack([x["control_scores"][i] for x in data]),axis=0)
        good=[k for _,k,x in results if x[typ]["controls_not_lower"]==0 and x[typ]["contrast_db"]>=SNR_GATE]
        ans[typ]=dict(median_control_excess_db_min_median_max=compact(v),controls_not_lower_min_median_max=compact(r),
                      encounters_above_control_median=int(np.count_nonzero(v>0)),
                      encounters_strictly_exceeding_all_controls=int(np.count_nonzero(r==0)),
                      encounters_exceeding_all_and_at_least_8dB=len(good),
                      distinct_prior_keys_exceeding_all_and_at_least_8dB=len(set(good)),
                      family_max_target_db=float(v.max()),family_max_null_ge_target=int(np.sum(control>=v.max())),
                      family_max_null_comparator_offsets=len(NULL))
    for k in ("exact_moving_over_stationary_db","exact_moving_over_opposite_db","absolute_shift_hz","range_migration_sample"):
        ans[k+"_min_median_max"]=compact([x[k] for x in data])
    for k in ("stationary_shares_integer_bin","opposite_shares_integer_bin","alternative_tx_bin_unchanged"):
        ans[k]=sum(bool(x[k]) for x in data)
    ans["motion_favors_over_stationary"]=sum(bool(x["exact_moving_over_stationary_db"]>0) for x in data)
    ans["actual_alias_direct_complex_relative_error_max"]=max(x["alias_direct_complex_relative_error"] for x in data)
    ans["height_5_and_15_m_abs_sample_shift_min_median_max"]=[compact([x["height_range_shift_abs_samples"][i] for x in data])
                                                             for i in (0,1)]
    ans["distinct_stationary_and_moving_folded_bins"]=len(data)-ans["stationary_shares_integer_bin"]
    ans["numerical_direct_relative_max"]=max(x["numerical"]["direct_time_relative_error"] for x in data)
    ans["numerical_parseval_relative_max"]=max(x["numerical"]["relative_parseval_error"] for x in data)
    return ans


def main(old_path):
    frozen=json.loads((AREA/"audit.json").read_bytes())
    prior=json.loads((MEMBER/"audit.json").read_bytes())
    domain,ext,_=M["old_regions"](old_path)
    track,ar=transient_retry(M["acquire"],ext)
    print("Anonymous historical 91-row response verified.",flush=True)
    data=geometry_retry()
    _,keys=M["historic_keys"](track,domain,data["packets"])
    geo,geo_receipt=M["cells_and_times"](data,frozen)
    rows,planned,lock=prelock(data,track,keys,geo,prior)
    lock.update(protocol_sha256=digest(HERE/"PROTOCOL.md"),same_source_reference_membership_sha256=digest(MEMBER/"audit.json"),
                direct_waveform_bytes_before_lock=0,primary_grid_m=250)
    locked=HERE/"prelock.json"
    payload=(json.dumps(lock,indent=2,sort_keys=True)+"\n").encode("utf8")
    if locked.exists():
        if locked.read_text(encoding="utf8").encode("utf8")!=payload:
            raise ValueError("Second run diverged from the preread storage commitment")
    else:
        locked.write_bytes(payload)
    print("Locked known waveform encounters and unique tile counts",lock["burst_encounters"],lock["planned_tile_counts"],flush=True)
    todo=[(g,y,x) for g,k in sorted(planned.items()) for y,x in sorted(k)]
    with ThreadPoolExecutor(max_workers=7) as pool:
        obtained=list(pool.map(read_wave,todo))
    tiles={key:a for key,a,r in obtained}
    group_proof={g:sorted([q for k,x,q in obtained if k[0]==g],key=lambda v:v["sha256"]) for g in src.GROUPS}
    scores=[readout(p,tiles,data["packets"]) for p in rows]
    g0=summary(scores)
    per={g:summary([r for r in scores if r[0]==g]) for g in src.GROUPS}
    details=dict(locks=digest(HERE/"prelock.json"),actual_aggregate_readout=g0,by_group=per,
                 prior_known_reference_keys=4,prespecified_burst_encounters=5,candidate_range_doppler_peak_bins=85,
                 per_encounter_equal_displaced_windows=len(NULL),total_echo_transfer_bytes=sum(q["bytes"] for k,a,q in obtained),
                 public_geometry_transfer_bytes=sum(q["bytes"] for q in geo_receipt),anonymous_query_receipt=ar,
                 wave_group_hash_receipts=group_proof,geometry_receipts=geo_receipt,
                 independently_validated_ship_echo_identities=None,complete_boat_population_known=False,
                 engineering_performance_scored=False,actual_absolute_illumination_verified=False)
    (HERE/"audit.json").write_text(json.dumps(details,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(g0,sort_keys=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ordinary_historical_geometry",type=Path)
    main(p.parse_args().ordinary_historical_geometry)
