"""Validate distinct whole-burst IW2 looks and independent date AIS opportunities in groups 21 and 24."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from pyproj import Geod
from shapely.geometry import box
from shapely.ops import unary_union


HERE=Path(__file__).resolve().parent
BASE=HERE.parent
SOURCE=BASE/"denmark_0674b9_iw2_group27_moving_windows"
ADMIT=BASE/"denmark_other_iw2_admission"
GROUPS=(21,24)
STEP=250
MAX_WAVE_BYTES=8<<20
MAX_OBJECTS=24
SPEED=.51444444
EARTH=Geod(ellps="WGS84")


def sha(data):
    return sha256(data).hexdigest()


def dump(name,body):
    path=HERE/name
    raw=(json.dumps(body,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError(f"Prior receipt mismatch: {name}")
    if not path.exists():
        path.write_bytes(raw)
    return sha(raw)


def get(path):
    return json.loads(path.read_bytes())


def read_exact_header(dan, admission, group):
    src,geo=dan["src"],dan["geo"]
    base=dan["BASE"].replace("/burst_33/",f"/burst_{group}/")
    old=admission["measurement_metadata"][str(group)]
    body,array_proof=src.read(base+"echo/zarr.json",4200)
    header,header_proof=src.read(base+"zarr.json?full_window_prefix=3300000",3300000,prefix=3300000)
    array=json.loads(body)
    rows,cols=array["shape"]
    sy,sx=array["chunk_grid"]["configuration"]["chunk_shape"]
    if ((rows,cols,sy,sx)!=(1548,24072,97,1505) or array["data_type"]!="complex64" or array["zarr_format"]!=3
        or array_proof["sha256"]!=old["public_metadata"][0]["sha256"] or
        sha(header[:1550000])!=old["public_metadata"][1]["sha256"]):
        raise ValueError("Live exact array identity or prior header prefix differs")
    packets=src.packets(header,rows)
    q=packets[0]
    declared=("rank","pri","swst","range_decimation","samples_per_line","swath_number",
              "tx_pulse_length","tx_pulse_start_freq","tx_ramp_rate")
    if (q["swath_number"],q["range_decimation"],q["samples_per_line"])!=(11,11,cols):
        raise ValueError("Original source group is not the prescribed IW2 array")
    for i,p in enumerate(packets):
        if (not p["sync_marker_valid"] or p["error_flag"] or p["signal_type_name"]!="echo" or
            p["pri_count"]!=q["pri_count"]+i or any(p[k]!=q[k] for k in declared)):
            raise ValueError("Public original packet mode or sequence differs")
    t=np.array([p["coarse_time"]-src.GPS_AT_EPOCH+p["fine_time"] for p in packets])
    raw_error=np.abs(np.diff(t)-q["pri"])
    candidates=[y*sy+16 for y in range(16)]
    selected=[s for s in candidates if np.max(raw_error[s:s+63])<=1/65536]
    if [src.iso(t[i]) for i in (695,758)]!=old["first_last_window_utc"] or 695 not in selected:
        raise ValueError("Original registered centre UTC or PRI continuity differs")
    fs=4*37.53472224e6*4/11
    chirp=round(q["tx_pulse_length"]*fs)
    return dict(t=t,q=q,base=base,bytes=[array_proof,header_proof],fs=fs,chirp=chirp,cols=cols,
                rows=rows,dr=geo.C/(2*fs),native_bins=cols-chirp+1,starts=selected,
                block_shape=(sy,sx),whole_group_pair_errors_outside_precision=np.flatnonzero(raw_error>1/65536).tolist(),
                whole_group_pri_max_error_microseconds=float(raw_error.max()*1e6),
                selected_windows_max_pri_error_microseconds=float(max(raw_error[s:s+63].max() for s in selected)*1e6))

def group_windows(geo, prod, native, cells, central_expected):
    t=native["t"]
    q=native["q"]
    rank=q["rank"]*q["pri"]
    delay=prod["suppression"]-prod["replica"]-prod["bias"]
    origin=geo.C/2*(rank+q["swst"]+delay)
    centre=t[0]+(len(t)-1)*q["pri"]/2
    dr=native["dr"]
    points=geo.xyz(*geo.inverse(cells[:,0,None]*STEP+np.array([0,0,STEP,STEP]),
                                cells[:,1,None]*STEP+np.array([0,STEP,0,STEP])))
    low,high=geo.crossings(prod["cal_angle"],prod["cal_gain"],6)
    limits={3:geo.crossings(prod["cal_angle"],prod["cal_gain"],3),6:(low,high)}
    best={}
    count={}
    for s in native["starts"]:
        whole=t[s:s+64]
        w=dict(time=whole,tx_time=whole-rank,alternate_tx_time=whole-rank-q["swst"],nominal_r0=origin,
               r0=geo.C/2*(rank+q["swst"]),range_axis=(dr,(native["native_bins"]-2)*dr),center_timing=centre)
        middle=whole[31]
        cmd=prod["sweep"]*(middle-centre)
        _,a=geo.two_way(prod["orbit"],points,np.array([middle-rank]))
        tighter=(a[:,:,0]-cmd)
        shared=(tighter.min(1)>=low+.05)&(tighter.max(1)<=high-.05)
        chosen=np.flatnonzero(shared)
        eligible,_=geo.support(cells[chosen].reshape(-1,2),STEP,w,prod,limits)
        passed=eligible["beam6_all_offsets"]
        count[s]=len(passed)
        for i in chosen:
            cell=tuple(int(v) for v in cells[i])
            if cell not in passed:
                continue
            error=float(abs(tighter[i].mean()))
            if cell not in best or (error,s)<best[cell]:
                best[cell]=error,s
    if count[695]!=central_expected:
        raise ValueError(f"Previous central 695 look did not reproduce {central_expected}; got {count[695]}")
    return best,count,origin


def region(cells):
    return unary_union([box(x*STEP,y*STEP,(x+1)*STEP,(y+1)*STEP) for x,y in cells])


def history(prior, transfer, archive, model, epoch):
    by_time={g:(float(n["t"][0]+epoch),float(n["t"][-1]+epoch)) for g,(n,_,_) in model.items()}
    charts={g:region(c) for g,(_,c,_) in model.items()}
    tracks,proof,loc=prior["local_ais"](archive,by_time,charts,transfer)
    coord=lambda p:tuple(np.floor(np.asarray(transfer["WGS_GRID"].transform(*p))/STEP).astype(int))
    counts=Counter()
    references={}
    for g,(p,cells,_) in model.items():
        tests=[]
        t=p["t"]+epoch
        for key,messages in tracks.items():
            matches=[]
            for s in p["starts"]:
                mid=(t[s]+t[s+63])/2
                point,_=loc(messages,mid,30.)
                if point is None:
                    continue
                c=coord(point)
                if c not in cells or cells[c][1]!=s:
                    continue
                other=[loc(messages,t[i],30.)[0] for i in (s,s+63)]
                exact=prior["brackets"](messages,mid)
                if exact is None or any(x is None or coord(x)!=c for x in other):
                    continue
                a,b,lo,hi=exact
                speed=EARTH.inv(*lo,*hi)[2]/(b-a)
                matches.append((cells[c][0],s,mid,exact,speed))
            if matches:
                _,s,mid,exact,speed=min(matches)
                tests.append((key,s,mid,exact,speed))
                counts[key]+=1
        references[g]=tests
    return references,dict(official_AIS=proof,whole_area_broadcast_keys=len(tracks),
        unique_qualified_two_groups=len(counts),both_groups_qualified_keys=sum(v>1 for v in counts.values()),
        unique_moving_1kn_keys=len({k for x in references.values() for k,_,_,_,v in x if v>=SPEED}),
        per_group={g:dict(strict_refs=len(v),moving_refs=sum(x[-1]>=SPEED for x in v),
                   original_central_look_refs=sum(x[1]==695 for x in v)) for g,v in references.items()})


def execute(archive,chart):
    prior27=runpy.run_path(str(SOURCE/"study.py"))
    prior=runpy.run_path(str(prior27["ORIG"]/"study.py"))
    transfer=runpy.run_path(str(prior["TRANSFER"]/"transfer.py"))
    nor=runpy.run_path(str(prior["BLIND"]/"detect.py"))
    inventory=runpy.run_path(str(BASE/"denmark_0674b9_group27_blind_rd"/"study.py"))["inventory"]
    ax=runpy.run_path(str(prior27["AXIS"]/"study.py"))
    den=runpy.run_path(str(prior27["DEN"]/"study.py"))
    path_model=runpy.run_path(str(prior["OLDER"]/"measure.py"))
    dan=runpy.run_path(str(prior["MEASURE"]/"measure_iw2.py"))
    src,geo=dan["src"],dan["geo"]
    adm=get(ADMIT/"admission.json")
    source_data={}
    production={}
    original_read=src.read
    with patch.object(src,"read",lambda *a,**k:nor["retry"](original_read,*a,**k)):
        with ThreadPoolExecutor(max_workers=4) as pool:
            pp=pool.submit(dan["production"])
            fo={g:pool.submit(prior27["footprint"],dan,adm["exact_cmr"][str(g)]) for g in GROUPS}
            native={g:read_exact_header(dan,adm,g) for g in GROUPS}
            production=pp.result()
            for g in GROUPS:
                footprint,start,cmr=fo[g].result()
                n=native[g]
                if abs(n["t"][0]-start)>.002:
                    raise ValueError("Public ASF and actual first-packet time differ")
                sea,proof=geo.load_ocean(chart,footprint.bounds)
                cells=geo.grid(footprint,sea,STEP)
                old=int(round(adm["header_conditioned_beam_areas_km2"][str(g)]["250"]/.0625))
                good,count,origin=group_windows(geo,production,n,cells,old)
                source_data[g]=dict(central_cells=old,all_packet_rows=len(n["t"]),
                      whole_group_pair_errors_outside_precision=n["whole_group_pair_errors_outside_precision"],
                      whole_group_pri_max_error_microseconds=n["whole_group_pri_max_error_microseconds"],
                      selected_windows_max_pri_error_microseconds=n["selected_windows_max_pri_error_microseconds"],
                      own_window_counts=count,one_window_per_water_cell=len(good),
                      fixed_cell_window_sha256=sha(json.dumps(sorted((x,y,s) for (x,y),(_,s) in good.items())).encode()),
                      new_conditional_water_km2=len(good)*.0625,geometry_metadata=n["bytes"]+[cmr],
                      nominal_sensing_start_UTC=src.iso(n["t"][0]),chart_receipt=proof)
                native[g]=(n,good,origin)
        cells_union=set().union(*(set(v[1]) for v in native.values()))
        pre= dump("geometry_lock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
             source_sha256=sha(Path(__file__).read_bytes()),process_method_sha256=sha((SOURCE/"study.py").read_bytes()),
             central_geometry_authority_sha256=sha((ADMIT/"admission.json").read_bytes()),
             production_identity=production["receipts"],pre_AIS_and_pre_waveform=True,
             conditional_area_union_km2=len(cells_union)*.0625,groups=source_data))
        print("New group geometry locked",[(g,v["one_window_per_water_cell"]) for g,v in source_data.items()],flush=True)
        epoch=src.EPOCH.timestamp()
        references,history_report=history(prior,transfer,archive,native,epoch)
        plans={}
        source_bytes={}
        for g,group in native.items():
            n,_,origin=group
            runs,objects=prior27["waves_plan"](prior,path_model,geo,production,n,references[g],origin,epoch)
            if len(runs)!=len(references[g]):
                raise ValueError("Admitted reference falls outside original waveform-range/control budget")
            if runs:
                sizes,rr=inventory(src,n)
                source_bytes[g]=dict(raw_object_count=len(objects),raw_byte_sum=sum(sizes[o] for o in objects),
                        publisher_objects=rr,plan_sha256=sha(json.dumps(objects).encode()))
                plans[g]=(runs,objects,sizes)
        budget=sum(x["raw_byte_sum"] for x in source_bytes.values())
        count=sum(x["raw_object_count"] for x in source_bytes.values())
        clock_lock=dump("reference_lock.json",dict(geometry_lock_sha256=pre,**history_report,
                      exact_wave_plans=source_bytes,waveform_objects=count,wave_byte_budget=budget,
                      waveform_used_before_reference_plan=False))
        print("New group strict official reference and waveform plan",history_report["per_group"],count,budget,flush=True)
        results={}
        all_bytes=[]
        if 0<count<=MAX_OBJECTS and budget<=MAX_WAVE_BYTES:
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={g:pool.submit(prior27["rms_wave"],dan,ax,den,production,native[g][0],native[g][2],runs,objs)
                      for g,(runs,objs,_) in plans.items()}
                for g,f in jobs.items():
                    r,v=f.result()
                    _,objs,sizes=plans[g]
                    if len(v)!=len(objs) or any(proof["bytes"]!=sizes[o] or proof["http"]!=200
                                                 for o,proof in zip(objs,v,strict=True)):
                        raise ValueError("Measured waveform transfer differs from registered exact object budget")
                    results[g]=dict(shape_measurements=r,exact_public_echo_bytes=sum(x["bytes"] for x in v),
                                    bounded_wave_sha256=[x["sha256"] for x in v])
                    all_bytes.extend(x["bytes"] for x in v)
        dump("measurement.json",dict(official_reference_plan_sha256=clock_lock,actual_object_count=len(all_bytes),
             actual_compressed_public_rfinject_echo_bytes=sum(all_bytes),profiles=results,
             bounded_8MiB_plan_realized=(len(all_bytes)==count and sum(all_bytes)==budget),same_Denmark_acquisition=True,
             independent_capture_or_actual_false_alarm_rate_scored=False,private_positions_or_waveforms_saved=False))
        print("Group24/21 wave support measured",results,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ordinary_verified_archive",type=Path)
    ap.add_argument("ordinary_exact_chart",type=Path)
    args=ap.parse_args()
    execute(args.ordinary_verified_archive,args.ordinary_exact_chart)
