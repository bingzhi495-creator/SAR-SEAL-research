"""Reference-conditioned Norway-to-Denmark replay on the two original measured VH windows."""
import argparse
from bisect import bisect_left
from datetime import datetime
from hashlib import sha256
import importlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
AIS = BASE / "denmark_0674b9_ais_stream_followup"
TRANSFER = BASE / "denmark_0674b9_signal_background_transfer"
MEASURE = BASE / "denmark_april_iw2_geometry"
OLD_G30 = BASE / "denmark_iw2_group30_blind"
BLIND = BASE / "norway_06685c_blind_OS_CFAR"
OLDER = BASE / "norway_06685c_fixed_AIS_echo_response"
DUAL = BASE / "norway_06685c_dual_aperture_motion_support"


def sha(b):
    return sha256(b).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def put(name,data):
    path=HERE/name
    body=(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=body:
            raise ValueError(f"Replayed data differ from existing {name}")
    else:
        path.write_bytes(body)
    return sha(body)


def supports_and_clock(transfer):
    spans={30:read(OLD_G30/"results_lock.json")["first_last_pulse_utc"],
           33:read(MEASURE/"geometry.json")["window"]["first_last_utc"]}
    parsed={g:tuple(datetime.fromisoformat(t.replace("Z","+00:00")).timestamp() for t in span)
            for g,span in spans.items()}
    grids={}
    for g,(path,expected) in transfer["GRID"].items():
        data=read(path)
        parent=data["centers_6933"]
        if data["epsg"]!=6933 or data["cell_size_m"]!=500 or len(parent)!=expected:
            raise ValueError("Unexpected published original Danish water support")
        polygons=[box(x-250,y-250,x+250,y+250) for x,y in parent]
        grids[g]=unary_union(polygons)
        if grids[g].area!=expected*250000.:
            raise ValueError("Published Danish water cells changed")
    return grids,spans,parsed


def local_ais(archive_path,clock,grids,transfer):
    follow=runpy.run_path(str(AIS/"study.py"))
    initial=set(sys.modules)
    with patch.object(sys,"path",sys.path.copy()):
        sys.path.insert(0,str(BASE/"denmark_measured_center_ais"))
        align=importlib.import_module("align_ais")
    transport=follow["Transport"]()

    class PinnedArchive(align.ArchiveBytes):
        def range(self,start,stop):
            if start>=stop:
                return b""
            if stop-start>self.limit-self.received:
                raise ValueError("Exceeded the official ZIP directory byte budget")
            body=transport.fetch(start,stop)
            self.length=follow["OBJECT_BYTES"]
            self.received+=len(body)
            return body

    def member_from_catalogue(url):
        if url!=follow["OBJECT"]:
            raise ValueError("Pinned AIS lookup belongs to another date")
        remote=PinnedArchive(url,64<<10)
        with ZipFile(remote) as f:
            item,=[m for m in f.infolist() if m.filename.lower().endswith(".csv")]
        if item.CRC!=follow["CSV_CRC"]:
            raise ValueError("Unexpected official compressed CSV CRC")
        return remote,item

    chunks=follow["standalone_source"](archive_path,align)
    times={g:float(np.mean(v)) for g,v in clock.items()}
    whole=transform(transfer["TO_WGS"].transform,unary_union(list(grids.values())))
    with patch.object(align,"official_zip_members",member_from_catalogue), patch.object(align,"remote_chunks",chunks):
        tracks,receipt=align.census("20240403",times,whole.bounds,None)
    for name in set(sys.modules)-initial:
        location=getattr(sys.modules[name],"__file__",None)
        if location and Path(location).resolve().is_relative_to(BASE):
            del sys.modules[name]
    return tracks,receipt | {"live_directory_network_bytes":transport.received},align.track_position


def brackets(track,middle):
    times=sorted(track)
    j=bisect_left(times,middle)
    if not 0<j<len(times) or times[j]==middle:
        return None
    a,b=times[j-1],times[j]
    if max(middle-a,b-middle)>30. or len(track[a])!=1 or len(track[b])!=1:
        return None
    return a,b,np.asarray(next(iter(track[a]))),np.asarray(next(iter(track[b])))


def admit(tracks,position,transfer,grid,clock):
    plan=[]
    diagnostics={}
    scope=transfer["WGS_GRID"]
    for g,(a,b) in clock.items():
        m=(a+b)/2
        at_mid=0
        rejected=0
        for key,track in tracks.items():
            p,_=position(track,m,30.)
            if p is None or not grid[g].covers(Point(*scope.transform(*p))):
                continue
            at_mid+=1
            bound=brackets(track,m)
            ends=[position(track,t,30.)[0] for t in (a,b)]
            if bound is None or any(u is None or not grid[g].covers(Point(*scope.transform(*u))) for u in ends):
                rejected+=1
                continue
            plan.append((g,key,bound,m))
        diagnostics[g]=dict(midpoint_qualified=at_mid,edge_or_velocity_unavailable=rejected,
                            admitted=sum(x[0]==g for x in plan))
    return sorted(plan,key=lambda x:x[:2]),diagnostics


def paths(base,geo,prod,w,bound,middle,epoch):
    a,b,lo,hi=bound
    t0,t1=a-epoch,b-epoch
    mid=middle-epoch

    def moving(t,height):
        fractions=(np.asarray(t)-t0)/(t1-t0)
        x=lo+fractions[:,None]*(hi-lo)
        return geo.xyz(x[:,0],x[:,1],height)

    def stationary(t,height):
        return np.broadcast_to(moving(np.array([mid]),height)[0],(len(t),3))

    def reverse(t,height):
        return moving(2*mid-t,height)

    tx=w["tx_time"]
    o=prod["orbit"]
    u=base["path"](o,moving,tx,0.)
    s=base["path"](o,stationary,tx,0.)
    v=base["path"](o,reverse,tx,0.)
    models={"moving":(u,u),"fixed_mean_lag":(np.full(len(u),u.mean()),u),"stationary":(s,s),"reverse_velocity":(v,v)}
    return models


def evaluate(dual,base,geo,prod,window,rc,reference,mid,epoch):
    models=paths(base,geo,prod,window,reference,mid,epoch)
    dr=geo.C/(2*geo.FS)
    origin=window["nominal_r0"]
    targets=np.concatenate([(x-origin)/dr for x,_ in models.values()])
    if int(np.floor(targets.min()))+int(min(dual["LAGS"]))<0 or (
            int(np.floor(targets.max()))+int(max(dual["LAGS"]))+1>=rc.shape[1]):
        return None
    scores={name:dual["surface"](rc,0,x,y,prod["carrier"],origin,dr,geo.C) for name,(x,y) in models.items()}
    result={"range_walk_native_samples":float(np.ptp((models["moving"][0]-origin)/dr))}
    for name,local in (("exact",False),("local_3x3",True)):
        target=dual["find"](scores["moving"],0,0,local)
        displaced=[dual["find"](scores["moving"],i,j,local) for i,j in dual["CONTROL"]]
        db=float(10*np.log10(target))
        result[name]=dict(os_contrast_db=db,beats_all_four=target>max(displaced),
                          passes_gate=bool(db>=dual["GATE_DB"] and target>max(displaced)),
                          moving_minus_comparison_db={k:float(10*np.log10(target/dual["find"](v,0,0,local)))
                                                      for k,v in scores.items() if k!="moving"})
    return result


def summary(rows):
    body={}
    for mode in ("exact","local_3x3"):
        values=[(key,v[mode]) for _,key,v in rows]
        body[mode]=dict(available_encounters=len(values),
            known_keys_with_conditional_support=len({k for k,r in values if r["passes_gate"]}),
            total_encounters_with_conditional_support=sum(r["passes_gate"] for _,r in values),
            encounters_above_all_four_equal_window_controls=sum(r["beats_all_four"] for _,r in values),
            OS_contrast_db_min_median_max=quantile([r["os_contrast_db"] for _,r in values]),
            moving_minus_comparison_db_min_median_max={k:quantile([r["moving_minus_comparison_db"][k] for _,r in values])
                                                     for k in ("fixed_mean_lag","stationary","reverse_velocity")})
    body["applied_range_walk_samples_min_median_max"]=quantile([v["range_walk_native_samples"] for _,_,v in rows])
    return body


def quantile(x):
    return np.quantile(x,[0.,.5,1.]).tolist() if len(x) else None


def run(archive):
    transfer=runpy.run_path(str(TRANSFER/"transfer.py"))
    grids,spans,clock=supports_and_clock(transfer)
    track,receipt,position=local_ais(archive,clock,grids,transfer)
    plan,diagnostics=admit(track,position,transfer,grids,clock)
    prior=read(AIS/"results.json")
    if receipt["crc32_of_public_csv"]!=prior["source"]["crc32_of_public_csv"] or (
            receipt["decoded_elapsed_date_prefix_rows"]!=prior["source"]["decoded_elapsed_date_prefix_rows"]):
        raise ValueError("The official chronological AIS source did not reproduce")
    if any(v["midpoint_qualified"]!=prior["reference_groups"][str(g)] for g,v in diagnostics.items()):
        raise ValueError("The prior independent Danish midpoint cohort did not reproduce")
    serial=[(g,key,a,b,x.tolist(),y.tolist(),m) for g,key,(a,b,x,y),m in plan]
    lock=put("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
        previous_Danish_AIS_result_sha256=sha((AIS/"results.json").read_bytes()),
        previous_original_blind_sha256=sha((TRANSFER/"blind_transfer.json").read_bytes()),
        expected_64_pulse_receiver_endpoints=spans, admission_by_group=diagnostics,
        anonymous_selected_reference_plan_sha256=sha(json.dumps(serial,separators=(",",":")).encode()),
        ordinal_waveform_rows=[695,759], original_waveform_opened=False))
    print("Official sparse Danish references and windows committed before echo.",diagnostics,flush=True)
    if not plan:
        put("audit.json",dict(plan_sha256=lock,official_anonymous_AIS_receipt=receipt,result=summary([]),
                              echo_opened=False,formal_confirmation_scored=False))
        return
    nor=runpy.run_path(str(BLIND/"detect.py"))
    base=runpy.run_path(str(OLDER/"measure.py"))
    dual=runpy.run_path(str(DUAL/"replay.py"))
    dan=runpy.run_path(str(MEASURE/"measure_iw2.py"))
    synthetic=dual["synthetic"]()
    production,windows,source=transfer["verified_sources"](dan,nor)
    geo=dan["geo"]
    epoch=dan["src"].EPOCH.timestamp()
    scores=[]
    numeric={}
    for g,key,bound,mid in plan:
        w=windows[g]
        t=w["time"][[0,-1]]+epoch
        if np.max(abs(t-np.asarray(clock[g])))>1e-6:
            raise ValueError("Original published Danish receiver times changed")
        info,rc=transfer["normalized_range"](geo,production,w)
        q=evaluate(dual,base,geo,production,info,rc,bound,mid,epoch)
        if q is not None:
            scores.append((g,key,q))
        numeric[g]=dict(supported_complete_same_Doppler_neighborhood=q is not None, shape=list(rc.shape),
            original_direct_filter_relative_error=info["processing"]["max_direct_range_error"],
            original_FFT_energy_relative_error=info["processing"]["parseval_error"])
    measured=sum(i["bytes"] for rs in source.values() for i in rs if i.get("data_class")=="echo")
    result=summary(scores)
    put("audit.json",dict(plan_sha256=lock,official_anonymous_AIS_receipt=receipt,result=result,
        acquired_reference_keys=len({z[1] for z in scores}),physically_supported_group_readout=numeric,
        genuine_waveform_bytes=measured,genuine_waveform_blocks=sum(i.get("data_class")=="echo" for s in source.values() for i in s),
        total_public_RF_and_geometry_bytes=sum(i["bytes"] for rs in source.values() for i in rs)+sum(i["bytes"] for i in production["receipts"]),
        full_fixed_window_public_echo_hashes_verified=True,synthetic_phase_sign=synthetic,
        genuine_sentinel_acquisition_count=1,independent_of_Norway_acquisition=True,unknown_population_metrics=None,
        vessel_identity_established=False,formal_confirmation_scored=False,source_positions_or_raw_saved=False))
    print(json.dumps(result,sort_keys=True),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_official_Danish_AIS_copy",type=Path)
    raise SystemExit(run(parser.parse_args().ordinary_official_Danish_AIS_copy))
