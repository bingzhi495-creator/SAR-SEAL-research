"""Retrospective checks for one held Finnish civilian reference in the replayed blind domain."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from types import FunctionType
from unittest.mock import patch

import numpy as np
from shapely.geometry import shape

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
PART=BASE/"finland_eb0c_partial_native_blind"
RADII=(120,200,240)
SHIFTS=(-2,-1,0,1,2)
SPECTRAL_EXPANSIONS=(1,2)
_CAPTURE={}
_SCAN=None
_STARTS=None


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(name,value):
    path=HERE/name
    payload=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes()!=payload:
        raise ValueError(f"Replayed output changed: {path}")
    if not path.exists():
        path.write_bytes(payload)
    return sha(path)


def capture(group,cells,geo,production,clock,rc,nor):
    s=next(_STARTS)
    output=_SCAN(group,cells,geo,production,clock,rc,nor)
    _CAPTURE[s]=(rc,output[0],clock)
    return output


def key_of(geo, point):
    return tuple(np.floor(np.asarray(geo.equal_area(*point))/250).astype(int))


def unique_reference(data,fi,src,geo,grid,native):
    import finland
    from daily_archive import acquire
    cache=data/fi["FIN"].name
    for n in ("record.bin","end.bin","2021-09-22-location.deflate","2021-09-22-metadata.deflate"):
        if not (cache/n).is_file():
            raise ValueError("Expected existing ordinary public university data members")
    proof=acquire(cache)
    clocks,classes,_=finland.load_day(cache)
    tr={k:v for k,v in clocks["receiver"].items() if k in classes}
    t=src.EPOCH.timestamp()+native["t"]
    matched=[]
    for start in native["starts"]:
        first,last=t[start],t[start+63]
        mid=(first+last)/2
        endpoints=[finland.at(tr,x,30.) for x in (first,mid,last)]
        for key in endpoints[0].keys() & endpoints[1].keys() & endpoints[2].keys():
            p=endpoints[1][key]
            direct=key_of(geo,p)
            if direct not in grid or grid[direct][1]!=start or any(key_of(geo,k[key])!=direct for k in endpoints):
                continue
            clock=np.asarray(sorted(tr[key]))
            j=np.searchsorted(clock,mid)
            if not 0<j<len(clock) or clock[j]==mid or any(len(tr[key][v])!=1 for v in clock[j-1:j+1]):
                continue
            pp=np.asarray([next(iter(tr[key][v])) for v in clock[j-1:j+1]])
            speed=fi["EARTH"].inv(*pp[0],*pp[1])[2]/(clock[j]-clock[j-1])
            matched.append((start,direct,p,pp,clock[j-1:j+1],mid,speed))
    row,=matched
    return row,proof


def detector_power(rc):
    return np.abs(np.fft.fftshift(np.fft.fft(rc*np.hanning(64).astype(np.float32)[:,None],
                                               axis=0,norm="ortho"),axes=0))**2


def score_boxes(power,bounds,nor,gate):
    bounds=np.asarray(bounds,dtype=int).reshape(-1,4)
    field,_,_=nor["search_frame"](power,bounds)
    out=[]
    for l,h,a,b in bounds:
        ff=np.arange(a,b+1)%64
        rr=np.arange(l,h+1)
        section=field[np.ix_(ff,rr)]
        spec,fast=np.unravel_index(np.argmax(section),section.shape)
        fx,rx=int(ff[spec]),int(rr[fast])
        os=float(section[spec,fast])
        threshold=nor["multiplier"](int(section.size))
        out.append(dict(native_frequency=fx,native_range=rx,
            tests=int(section.size),local_peaks=int(np.count_nonzero(section)),
            signed_threshold_margin_db=None if not os else round(float(10*np.log10(os/threshold)),6),
            peak_passed_fixed_same_freq_gate=gate["agrees_with_controls"](power,fx,rx) if os else False,
            normalized_ratio=os/threshold))
    return out


def public_margin(scores):
    out=[]
    for row in scores:
        out.append({k:v for k,v in row.items() if k not in ("native_range","native_frequency","normalized_ratio")})
    return out


def spectrum(pwr,pred_r,pred_f,nor,gate,native_guard):
    f=int(np.rint(pred_f))
    r=int(np.rint(pred_r))
    return score_boxes(pwr,[(r-3,r+3,f-1,f+1)],nor,gate)[0] if (
                r-3>=gate["GUARD"] and r+3+gate["GUARD"]<pwr.shape[1] and
                native_guard[0]<=r-3 and r+3<native_guard[1]) else None


def illumination(src,geo,fi,prod,native,reference,data,plans):
    chart=data/"independent_pass_inventory"/"catalog_cache"/"ocean.json"
    import screen
    import shapely
    cache=data/fi["FIN"].name
    feature,=[f for f in fi["read"](cache/"matched.geojson")["features"] if f["properties"]["index"]==0]
    polygon=shape(feature["geometry"]).intersection(screen.masks(cache,data)["FIN"])
    ocean,_=geo.load_ocean(chart,polygon.bounds)
    candidate_start,(x,y),p,pp,bounds,mid,speed=reference
    inside=bool(shapely.covers(ocean,shapely.box(x*250,y*250,(x+1)*250,(y+1)*250)))
    points=geo.xyz(*geo.inverse(np.array([0,0,250,250])+x*250,np.array([0,250,0,250])+y*250))[None]
    q=native["q"]
    lo,hi=geo.crossings(prod["cal_angle"],prod["cal_gain"],6)
    angular=[]
    for s in native["starts"]:
        win=native["t"][s:s+64]
        tx=win-q["rank"]*q["pri"]
        cmd=prod["sweep"]*(win-native["full_center"])
        row=[]
        for t in (tx,tx-q["swst"]):
            r,a=geo.two_way(prod["orbit"],points,t)
            relative=a-cmd
            row.append(float(min(relative.min()-(lo+.05),hi-.05-relative.max())))
        angular.append(row)
    index=native["starts"].index(candidate_start)
    def rounding(rad):
        return round(rad,7)
    return dict(inside_350m_inset_natural_earth_full_sea_cell=inside,
        selected_window_two_clock_worst_signed_beam_margins_deg=[rounding(z) for z in angular[index]],
        largest_joint_signed_beam_margin_among_existing_windows_deg=rounding(max(min(v) for v in angular)),
        windows_passing_both_clock_beam_only=sum(min(v)>=0 for v in angular),
        windows_passing_first_clock_beam_only=sum(v[0]>=0 for v in angular),
        windows_passing_second_clock_beam_only=sum(v[1]>=0 for v in angular),
        total_existing_windows=len(angular))


def analyze(fi,src,geo,prod,native,all_grid,strict_grid,plans,nor,gate,candidates,data):
    reference,proof=unique_reference(data,fi,src,geo,all_grid,native)
    s,cell,point,pp,ab,mid,speed=reference
    center=fi["WGS_LOCAL"].transform(*point)
    cells=list(all_grid)
    xy=np.asarray(cells)*250+125
    local=np.column_stack(fi["GRID_LOCAL"].transform(*xy.T))
    d=np.linalg.norm(local-center,axis=1)
    same=np.asarray([all_grid[c][1]==s for c in cells])
    strict=np.asarray([c in strict_grid for c in cells])
    ra={}
    for r in RADII:
        near=d<=r
        ra[r]=dict(all_window_centres=int(near.sum()),actual_same_window_centres=int((near&same).sum()),
            strict_centres_any_window=int((near&strict).sum()),strict_centres_same_window=int((near&strict&same).sum()))
    rc,before,win=_CAPTURE[s]
    pwr=detector_power(rc)
    own=plans[s]
    own_index=own["grid"].index(cell)
    row=np.asarray(own["limits"][own_index])
    for r,v in ra.items():
        chosen=[own["grid"].index(c) for c,near in zip(cells,(d<=r)&same,strict=True) if near]
        sections=score_boxes(pwr,own["limits"][chosen],nor,gate)
        if sections:
            positive=sum(a["normalized_ratio"]>1 for a in sections)
            biggest=max(sections,key=lambda a:a["normalized_ratio"])
            v["highest_cell_original_margin_db"]=biggest["signed_threshold_margin_db"]
            v["cells_exceeding_original_OS_threshold"]=positive
        else:
            v["highest_cell_original_margin_db"]=None
            v["cells_exceeding_original_OS_threshold"]=0
        v["alarms_before_dedup_same_window"]=int(sum(np.hypot(a[-2]-center[0],a[-1]-center[1])<=r for a in before))
        for a,rows in candidates["measured"].items():
            v[a+"_after_dedup_same_window"]=int(sum(p[2]==s and np.hypot(p[-2]-center[0],p[-1]-center[1])<=r for p in rows))
    shifts=score_boxes(pwr,[row+np.array([0,0,k,k]) for k in SHIFTS],nor,gate)
    extensions=score_boxes(pwr,[row+np.array([0,0,-k,k]) for k in SPECTRAL_EXPANSIONS],nor,gate)
    contrasts={}
    for offset in (1,2):
        counterparts=[(cell[0]+dx,cell[1]+dy) for dx,dy in
                      ((offset,0),(-offset,0),(0,offset),(0,-offset))]
        ids=[own["grid"].index(p) for p in counterparts if p in own["grid"]]
        variants=score_boxes(pwr,np.asarray([
            [int(round((l+h)/2-(row[1]-row[0])/2)),int(round((l+h)/2-(row[1]-row[0])/2))+row[1]-row[0],
             int(round((a+b)/2-(row[3]-row[2])/2)),int(round((a+b)/2-(row[3]-row[2])/2))+row[3]-row[2]]
             for l,h,a,b in own["limits"][ids]],dtype=int).reshape(-1,4),nor,gate)
        vals=[x["signed_threshold_margin_db"] for x in variants if x["signed_threshold_margin_db"] is not None]
        contrasts[offset*250]=dict(equal_area_same_window_axis_mirrors=len(variants),finite_max_margins=len(vals),
            margin_min_median_max_db=None if not vals else [round(float(v),6) for v in np.percentile(vals,[0,50,100])],
            would_exceed_original_threshold=sum(x["normalized_ratio"]>1 for x in variants))
    tx=win["tx_time"]
    mid_index=tx-tx.mean()
    drift=native["t"][s:s+64]
    shift_seconds=drift-drift.mean()
    path_pts=point[None]+(pp[1]-pp[0])[None]*shift_seconds[:,None]/(ab[1]-ab[0])
    traj=geo.xyz(*path_pts.T)
    still=geo.xyz(*point)[None]
    moving,_=geo.two_way(prod["orbit"],traj,tx)
    fixed,_=geo.two_way(prod["orbit"],still,tx)
    moving=np.diag(moving)
    fixed=fixed[0]
    vel=-2*prod["carrier"]/geo.C
    hz=[float(vel*(v@mid_index)/(mid_index@mid_index)) for v in (moving,fixed)]
    mrange,srange=[float((np.mean(v)-win["nominal_r0"])*(2*geo.FS/geo.C)) for v in (moving,fixed)]
    coord=[64*(freq*native["q"]["pri"]+.5) for freq in hz]
    sx=native["block_shape"][1]
    extent=(own["columns"][0]*sx,min(native["cols"],(own["columns"][-1]+1)*sx)-native["chirp"]+1)
    truth={}
    for label, slant, freq in (("moving",mrange,coord[0]),("static",srange,coord[1]),
                      ("moving_conjugate",mrange,-coord[0]),("static_conjugate",srange,-coord[1])):
        tiny=spectrum(pwr,slant,freq,nor,gate,extent)
        is_in=(round(slant)>=row[0] and round(slant)<=row[1] and
                                   round(freq)%64 in set(np.arange(row[2],row[3]+1)%64))
        truth[label]=dict(center_rounds_inside_original_native_opportunity=bool(is_in),
                          tiny_same_support_window=public_margin([tiny])[0] if tiny is not None else None)
    motion=dict(absolute_speed_only_for_reference_gate_at_least_1kn=bool(speed>=.51444444),
        computed_moving_minus_static_doppler_bins=round(float(coord[0]-coord[1]),5),
        tiny_tapered_spectral_controls=truth,
        moving_center_minus_original_best_peak=(dict(
            signed_folded_bins=round(float((shifts[2]["native_frequency"]-coord[0]+32)%64-32),4),
            native_range_bins=round(float(shifts[2]["native_range"]-mrange),4))
            if shifts[2]["signed_threshold_margin_db"] is not None else None))
    return dict(group0_civil_refs=1, baseline_ais_archive=proof,
        measured_cell_has_a_real_native_opportunity=True, own_cell_in_strict_domain=cell in strict_grid,
        original_cell_rect_width_in_native_range=int(row[1]-row[0]+1),
        original_cell_rect_width_in_native_frequency=int(row[3]-row[2]+1),
        fixed_center_shift_boxes={k:v for k,v in zip(SHIFTS,public_margin(shifts),strict=True)},
        fixed_center_widened_boxes={k:v for k,v in zip(SPECTRAL_EXPANSIONS,public_margin(extensions),strict=True)},
        same_window_spatial_controls=contrasts, physical_motion=motion,
        signed_fixed_diagnostic_radius_support=ra,
        illumination=illumination(src,geo,fi,prod,native,reference,data,plans),
        has_individual_or_alarm_coordinate_output=False,posthoc_reference_evaluation=True,formal_work_point_scored=False)


def run(data):
    global _SCAN,_STARTS
    part=runpy.run_path(str(PART/"study.py"))
    fi=runpy.run_path(str(part["OLD"]))
    sys.path.insert(0,str(fi["FIN"]))
    static=runpy.run_path(str(fi["FIN"]/"partial_static_rd.py"))
    april=runpy.run_path(str(fi["APRIL"]))
    _,_,_,_,_,gate,transfer,nor,dan=april["modules"]()
    src,geo=dan["src"],dan["geo"]
    src.EPOCH=fi["EPOCH"]
    src.GPS_AT_EPOCH=(src.EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
    original=src.read
    lock=read(PART/"prelock.json")
    with patch.object(src,"read",lambda *a,**k:april["retry"](original,*a,**k)):
        prod,ps=part["inputs"](data,fi,src,geo,static["orbital"])
        native,ns=part["headers"](fi,src,prod)
        plans,sizes,broad,strict,summary=part["plan"](data,fi,src,geo,prod,native,nor,gate,transfer)
        for field in ("geo_strict_sha256","geo_measured_sha256","budget_plan_sha256","planned_echo_bytes",
                      "planned_objects","official_geom_sha256","objects_per_window"):
            if json.loads(json.dumps(summary[field]))!=lock[field]:
                raise ValueError(f"Prior exact range or geometry does not reproduce: {field}")
        o=transfer["scan"]
        _SCAN=FunctionType(o.__code__,o.__globals__|{"TO_LOCAL":fi["GRID_LOCAL"]})
        _STARTS=iter(plans)
        shadow=transfer | {"scan":capture}
        c,observed=part["waveform"](fi,src,geo,prod,native,plans,sizes,shadow,nor,gate)
    expected=read(PART/"blind.json")
    for field,val in observed.items():
        if expected[field]!=json.loads(json.dumps(val)):
            raise ValueError(f"Previously committed blind result differs: {field}")
    committed=save("blind_replay.json",dict(original_plan_sha256=sha(PART/"prelock.json"),
                       original_blind_sha256=sha(PART/"blind.json"),protocol_sha256=sha(HERE/"PROTOCOL_ZH.md"),
                       reference_not_read_before_replay_receipt=True,all_exact_preserved=True,
                       ordered_echo_sha256=observed["ordered_echo_sha256"],actual_echo_bytes=observed["echo_bytes"],
                       original_and_fixed_alarm_counts={k:{a:b["final_blind_alerts"] for a,b in v.items()}
                                                       for k,v in observed["arms"].items()}))
    print("Full blind exact",committed,flush=True)
    diagnosis=analyze(fi,src,geo,prod,native,broad,strict,plans,nor,gate,c,data)
    save("diagnosis.json",dict(blind_replay_sha256=committed)|diagnosis)
    print(json.dumps({k:v for k,v in diagnosis.items() if k not in ("baseline_ais_archive",)},sort_keys=True),flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("data_root",type=Path)
    run(a.parse_args().data_root)
