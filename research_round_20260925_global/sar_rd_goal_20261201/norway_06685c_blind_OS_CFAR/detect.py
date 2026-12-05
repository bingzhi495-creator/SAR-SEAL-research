"""Blind standardized native RD coverage with ordinary original RFInject waveform bytes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import requests
from scipy.ndimage import maximum_filter
from scipy.optimize import brentq,linear_sum_assignment
from scipy.signal import fftconvolve
from urllib3.exceptions import HTTPError
from zstandard import ZstdDecompressor

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
MEMBER=BASE/"norway_06685c_ais_grid_membership"
AREA=BASE/"norway_06685c_focused_clock_water"
with patch.object(sys,"path",[str(MEMBER),*sys.path]):
    M=runpy.run_path(str(MEMBER/"match.py"))
P=M["STUDY"]
CORE=P["CORE"]
S=M["src"]
C=S.C
G=S.GROUPS
SCALE=250
N=64
INVENTORY="https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/"+S.ROOT.split("/resolve/")[1]
RSHIFT=np.array([-48,-42,-36,-30,-24,-18,18,24,30,36,42,48])
DSHIFT=np.array([-16,-12,-8,-4,4,8,12,16])
RSH,DSH=np.array(list(product(RSHIFT,DSHIFT))).T
RANK=72
MODELED_CELL_PFA=1e-4
LOS_SPEED=6.
SUPPRESS=240.


def sha(x):
    return sha256(x).hexdigest()


def dump(name,x):
    b=(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8")
    path=HERE/name
    if path.exists():
        if path.read_bytes()!=b:
            raise ValueError(f"Replay would replace previously committed {name}")
    else:
        path.write_bytes(b)
    return sha(b)


def retry(fn,*args,**kwargs):
    for attempt in range(3):
        try:
            return fn(*args,**kwargs)
        except (HTTPError,requests.RequestException,TimeoutError):
            if attempt==2:
                raise
        except RuntimeError as e:
            if attempt==2 or not (str(e).startswith("Bounded public read failed:")
                                  or str(e).endswith("did not return public HTTP 200: None")):
                raise


def geometry():
    original=S.packets
    with patch.object(S,"packets",lambda g:retry(original,g)):
        out=M["lock_geometry"]()
    prior=(AREA/"audit.json").read_bytes()
    geo,proof=M["cells_and_times"](out,json.loads(prior))
    return out,geo,proof,sha(prior)


def inventory(g):
    u=INVENTORY+f"burst_{g}/echo/c"
    q={"recursive":"true","limit":300}
    b,r=retry(S.SOURCE.read,u,120000,params=q)
    rows=json.loads(b)
    size={tuple(map(int,n["path"].split("/")[-2:])):int(n["size"]) for n in rows
          if n["type"]=="file" and n["path"].startswith(S.ROOT.split("/resolve/")[1]+f"burst_{g}/echo/c/")}
    old,_=S.load_previous(f"signal_{g}.json")
    if set(size)!=set(product(range(16),range(16))) or len(rows)!=256 or sum(size.values())!=old["compressed_bytes"]:
        raise ValueError("Exact publisher cache object inventory no longer matches prior complete public measurement")
    return size,r


def cache_tile(srcfolder,g,y,x):
    folder=(srcfolder/str(g)/"chunks").resolve(strict=True)
    if not folder.is_relative_to(srcfolder):
        raise ValueError("Data must resolve inside the public raw object cache")
    p=(folder/f"{y}_{x}.zst").resolve(strict=True)
    if p.parent!=folder or not p.is_file() or p.suffix!=".zst":
        raise ValueError("Source echo object moved outside the exact cache")
    return p


def range_data(srcfolder,g,h,size):
    fs=S.FS
    n=round(fs*h["tx_pulse_length"])
    t=np.arange(n)/fs
    samples=np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(n)
    kernel=samples.astype("<c8")[None,::-1].conj()
    normalized=np.empty((1409,23684-n+1),dtype="<c8")
    proof=[]
    direct=[]
    zstd=ZstdDecompressor()
    obj=S.ROOT+f"burst_{g}/echo/c/0/0"
    witness,rec=retry(S.SOURCE.read,obj,340000,class_="verified_public_waveform")
    if len(witness)!=size[0,0] or sha(witness)!=sha(cache_tile(srcfolder,g,0,0).read_bytes()):
        raise ValueError("Preselected public transport witness differs from ordinary local cache")
    for y in range(16):
        pieces=[]
        for x in range(16):
            b=cache_tile(srcfolder,g,y,x).read_bytes()
            if len(b)!=size[y,x]:
                raise ValueError("Byte length failed current independent publisher listing")
            w=zstd.decompress(b,max_output_size=89*1481*8)
            arr=np.frombuffer(w,dtype="<c8").reshape(89,-1)
            pieces.append(arr[:min(89,1409-y*89),:min(1481,23684-x*1481)])
            proof.append(sha(b))
        q=np.hstack(pieces)
        if not np.isfinite(q).all() or np.any(~np.any(q!=0,axis=1)):
            raise ValueError("Complete cached public waveform block contains invalid echoes")
        rc=fftconvolve(q,kernel,axes=1,mode="valid")
        normalized[y*89:y*89+len(q)]=rc
        for i,j in ((0,0),(len(q)//2,rc.shape[1]//2),(len(q)-1,rc.shape[1]-1)):
            score=np.vdot(samples,q[i,j:j+n])
            direct.append(abs(score-rc[i,j]))
    err=float(max(direct)/np.max(abs(normalized)))
    if err>4e-6 or not np.isfinite(normalized).all():
        raise ValueError("Direct waveform matched filter verification failed")
    return normalized,dict(number_tiles=len(proof),cached_echo_bytes=sum(size.values()),
                           ordered_group_sha256=sha("".join(proof).encode()),direct_relative_error=err,
                           direct_points=len(direct),network_witness=rec)


def lock_windows(geo,prod):
    kept=np.array(sorted(geo["cells"][SCALE]["focus_6_shared"]),dtype=int)
    x=kept[:,0,None]*SCALE+np.array([0,0,SCALE,SCALE])
    y=kept[:,1,None]*SCALE+np.array([0,SCALE,0,SCALE])
    lon,lat=P["INVERSE"].transform(x,y)
    heights=CORE["altitude"](geo["heights"],lon,lat)
    xyz=S.GEO.xyz(lon,lat,heights)
    centres=S.GEO.xyz(lon.mean(1),lat.mean(1),heights.mean(1))
    clocks,axis,command,_,_,_,ref=geo["aperture"]
    orbit=prod["orbit"]
    guess,_=CORE["geometrical_starts"](orbit,centres,clocks[0],axis[0][0],command["focus"])
    starts=P["STARTS"][np.argmin(abs(guess[:,None]-P["STARTS"]),axis=1)]
    return kept,xyz,starts,clocks[0],ref


@lru_cache(maxsize=1024)
def multiplier(tests):
    rates=np.arange(len(RSH),len(RSH)-RANK,-1,dtype=float)
    logp=np.log(MODELED_CELL_PFA/tests)
    return brentq(lambda z: np.sum(np.log(rates/(rates+z)))-logp,0.,200.)


def rectangles(corners,tx,orb,origin,rate,carrier):
    r,_=S.GEO.two_way(orb,corners,tx)
    dt=tx-tx.mean()
    fd=(-2*carrier/C)*(r@dt)/(dt@dt)
    width=fd.shape[1]
    if width!=4:
        raise ValueError("Expected fixed four-corner ground support")
    sl=(r-origin)*2*S.FS/C
    low=np.floor(sl.min(axis=(1,2))).astype(int)-1
    hi=np.ceil(sl.max(axis=(1,2))).astype(int)+1
    freq=2*carrier/C*LOS_SPEED
    fy=np.floor(((fd.min(axis=1)-freq)/rate+.5)*N).astype(int)-1
    fh=np.ceil(((fd.max(axis=1)+freq)/rate+.5)*N).astype(int)+1
    return np.column_stack((low,hi,fy,fh))


def search_frame(fft,bounds):
    """Evaluate local ordered statistics only for measured peaks in any fixed rectangle."""
    eligible=np.zeros(fft.shape,dtype=bool)
    for l,h,a,b in bounds:
        if l-max(RSH)<0 or h+max(RSH)>=fft.shape[1] or b-a+1>=N:
            raise ValueError("CFAR support extends beyond guaranteed measured rectangle")
        eligible[(np.arange(a,b+1)%N),l:h+1]=True
    local=(fft==maximum_filter(fft,size=(3,3),mode=("wrap","nearest")))&eligible
    r,c=np.nonzero(local)
    score=np.zeros_like(fft)
    for k in range(0,len(r),4500):
        a,b=r[k:k+4500],c[k:k+4500]
        values=fft[(a[:,None]+DSH)%N,b[:,None]+RSH]
        order=np.partition(values,RANK-1,axis=1)[:,RANK-1]
        if np.any(order<=0.) or not np.isfinite(order).all():
            raise ValueError("OS reference neighborhood has no finite positive power")
        score[a,b]=fft[a,b]/order
    return score, int(len(r)),int(np.count_nonzero(eligible))


def detect_group(g,geo,prod,p,rc):
    ids,coords,starts,time,origin=lock_windows(geo,prod)
    r0=origin[0 if g==30 else 1]
    prf=1/p["pri"]
    declarations={}
    reports=[]
    max_error=0.
    tests=0
    physical_bins=0
    peaks=0
    taper=np.hanning(N).astype(np.float32)[:,None]
    for k in np.unique(starts):
        group=np.flatnonzero(starts==k)
        t=time[k:k+N]
        bounds=rectangles(coords[group],t,prod["orbit"],r0,prf,prod["carrier"])
        measured=rc[k:k+N]*taper
        f=np.fft.fftshift(np.fft.fft(measured,axis=0,norm="ortho"),axes=0)
        energy=np.sum(abs(measured)**2,dtype=np.float64)
        power=abs(f)**2
        err=abs((power.sum()-energy)/energy)
        max_error=max(max_error,float(err))
        ratios,n,u=search_frame(power,bounds)
        peaks+=n
        physical_bins+=u
        for j,(a,b,c,d) in zip(group,bounds,strict=True):
            height=d-c+1
            width=b-a+1
            tested=int(height*width)
            tests+=tested
            band=np.arange(c,d+1)%N
            q=ratios[np.ix_(band,np.arange(a,b+1))]
            limit=multiplier(tested)
            f,rg=np.unravel_index(np.argmax(q),q.shape)
            if q[f,rg]>limit:
                values=ids[j]*SCALE+SCALE/2
                reports.append((float(q[f,rg]/limit),g,int(k),int(band[f]),int(a+rg),float(values[0]),float(values[1])))
        declarations[int(k)]=len(group)
    if max_error>5e-6:
        raise ValueError("Measured Hann Fourier energy check failed")
    return reports,set(map(tuple,ids)),dict(number_ground_cells=len(ids),range_doppler_opportunities_with_repeats=tests,
          distinct_native_test_bins_across_selected_frames=physical_bins,actual_local_peaks_read=peaks,
          passed_cells=len(reports),number_distinct_time_windows=len(declarations),parseval_max_relative_error=max_error)


def dedup(raw):
    ordered=sorted(raw,key=lambda q:(-q[0],*q[1:]))
    wave=set()
    exact=[]
    for row in ordered:
        k=tuple(row[1:5])
        if k not in wave:
            exact.append(row)
            wave.add(k)
    final=[]
    cross=0
    for row in exact:
        old=next((r for r in final if (r[5]-row[5])**2+(r[6]-row[6])**2 <= SUPPRESS**2),None)
        if old is None:
            final.append(row)
        elif old[1]!=row[1]:
            cross+=1
    return final,dict(before_native_dedup=len(raw),identical_native_peak_suppressed=len(raw)-len(exact),
                      spatially_suppressed=len(exact)-len(final),cross_group_spatially_suppressed=cross,
                      final_blind_alerts=len(final))


def assess(rawdir,geo,data,alerts,domain_by_group):
    old,ext,_=M["old_regions"](rawdir)
    track,rece=retry(M["acquire"],ext)
    _,keys=M["historic_keys"](track,old,data["packets"])
    seats={}
    for g in G:
        part=geo[g]
        mask=domain_by_group.get(g,set())
        t=part["times"]
        mid=np.mean(t[[0,-1]])
        seats[g]=set()
        for key in keys:
            p=M["interpolated"](track[key],mid,30.)
            if p is None:
                continue
            cell=M["cell_at"](p[0],SCALE)
            if cell not in mask:
                continue
            exact=M["fixed_cell_times"](cell,SCALE,part)
            each=[M["interpolated"](track[key],x,30.) for x in exact]
            if all(q is not None and M["cell_at"](q[0],SCALE)==cell for q in each):
                seats[g].add(key)
    union=set.union(*seats.values())
    order=tuple(sorted(union))
    dist=np.full((len(alerts),len(order)),np.inf)
    for i,(_,g,start,y,x,p,q) in enumerate(alerts):
        t=geo[g]["times"]
        s=np.mean(t[[start,start+63]])
        for j,k in enumerate(order):
            if k in seats[g] and (w:=M["interpolated"](track[k],s,30.)) is not None:
                dist[i,j]=np.linalg.norm(np.asarray(w[0])-[p,q])
    results={}
    for radius in (120,200,240):
        i,j=linear_sum_assignment(np.where(dist<=radius,dist,1_000_000))
        good=dist[i,j]<=radius
        reached=dist[i[good],j[good]]
        n=int(np.count_nonzero(good))
        results[radius]=dict(known_keys_matched=n,nonmatched_known_keys_in_available_scope=len(union)-n,
                             unmatched_alert_identity_unknown=len(alerts)-n,
                             ground_distance_min_max_m=[float(min(reached)),float(max(reached))] if len(reached) else None)
    return dict(documented_reference_keys=len(keys),current_physically_qualified_known_keys=len(union),
                prior_reference_eligible_views_by_group={g:len(v) for g,v in seats.items()},
                known_keys_eligible_both_views=len(set.intersection(*seats.values())),
                anonymous_AIS_receipt=rece,prespecified_distances=results,
                false_alarm_rate_actual=None,whole_population_precision=None,whole_population_recall=None)


def main(source,old):
    source=source.resolve(strict=True)
    if source.name!="private" or source.parent.name!="norway_rd_search":
        raise ValueError("Use the exact known ordinary RFInject object cache described by the original published reader")
    data,geo,gr,dige=geometry()
    inv={}
    for g in G:
        inv[g]=inventory(g)
    plan={g: len(geo[g]["cells"][SCALE]["focus_6_shared"]) for g in G}
    opened=set.union(
        *(geo[g]["cells"][SCALE]["focus_6_shared"] for g in G))
    if len(opened)!=14478:
        raise ValueError("Full independently verified chart aperture to be held blind has changed")
    contract=dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),base_area_audit_sha256=dige,
                  area_cells_union=len(opened),area_km2=len(opened)*SCALE**2/1e6,cells_per_group=plan,
                  desired_modeled_geo_cell_pfa=MODELED_CELL_PFA,los_speed_margin_m_s=LOS_SPEED,os_rank=RANK,
                  delay_lags=RSHIFT.tolist(),doppler_offsets=DSHIFT.tolist(),public_inventories=[v[1] for v in inv.values()],
                  AIS_reference_opened=False,any_waveform_opened=False)
    frozen=dump("prelock.json",contract)
    print("Prelocked full ground-cell area; no AIS or waveform opened.",flush=True)
    found=[]
    resolved={}
    eligible={}
    for g in G:
        h=data["packets"][g][0]
        rc,source_trace=range_data(source,g,h,inv[g][0])
        cand,cells,scan=detect_group(g,geo[g],data["production"],h,rc)
        del rc
        found.extend(cand)
        eligible[g]=cells
        resolved[g]=dict(source=source_trace,scan=scan)
        print("Blind scans complete",g,scan["number_ground_cells"],scan["passed_cells"],flush=True)
    retained,counts=dedup(found)
    union=set.union(*eligible.values())
    if len(union)!=len(opened):
        raise ValueError("Assigned whole-area physical search support did not all execute")
    raw_digest=sha(np.asarray(retained,dtype="<f8").tobytes())
    blind=dict(prelock_sha256=frozen,anonymous_blind_alert_commitment=raw_digest,
               geometry_receipts=gr,full_search_area_km2=len(union)*SCALE**2/1e6,
               actual_unique_searched_ground_cells=len(union),public_group_physics_and_source=resolved,
               dedup=counts,AIS_reference_opened=False)
    blind_sha=dump("blind.json",blind)
    print("Blind count digest completed; starting authorized independent AIS check.",flush=True)
    truth=assess(old,geo,data,retained,eligible)
    write=dict(blind_sha256=blind_sha,actual_grid_area_km2=blind["full_search_area_km2"],anonymous_results=truth,
               actual_blind_alerts=counts["final_blind_alerts"],whole_scene_engineering_scored=False,
               absolute_electrical_illumination_verified=False)
    dump("audit.json",write)
    print(json.dumps(write,sort_keys=True),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("ordinary_original_waveform_directory",type=Path)
    a.add_argument("ordinary_historical_geometry",type=Path)
    x=a.parse_args()
    main(x.ordinary_original_waveform_directory,x.ordinary_historical_geometry)
