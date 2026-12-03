"""Replay Borneo fixed pairs in a pressure-limited, predeclared disjoint 64-pulse aperture."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "borneo_3aed_facility_echo"
sys.path.insert(0,str(OLD))
import contrast as old

COUNT = old.COUNT
CAP = 5 * 1024**2
OLD_LOCK = "6140c3528de53717a88052abd204cdd496e94465afe5ff378551a7f6e40a2f52"
METRICS = ("facility_over_matched_water_db","facility_over_its_wrong_phase_db",
           "facility_over_matched_water_incoherent_db","water_right_over_wrong_phase_db")


def dump(name,data):
    body=(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf8")
    (HERE/name).write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def fixed_geometry(ocean_file):
    data=ocean_file.read_bytes()
    if hashlib.sha256(data).hexdigest()!=old.source.OCEAN_SHA256:
        raise ValueError("Ocean polygon checksum disagrees")
    sea=old.shape(json.loads(data)["features"][0]["geometry"])
    points,chart=old.controls.chart()
    beam,digest=old.load_record("borneo_3aed_fixed_calibrated_pattern")
    b=beam["iw2_vh_aux_cal"]["gain_intervals_deg_on_table_grid"]["3"]
    with ThreadPoolExecutor(2) as pool:
        geos=list(pool.map(lambda x:old.geometries(x["group"],x,points,sea),
                           beam["measured_pattern_projected_window_replay"]))
    data=(OLD/"LOCK.json").read_bytes()
    if hashlib.sha256(data).hexdigest()!=OLD_LOCK:
        raise ValueError("Previous geometry lock does not match the published witness")
    initial=json.loads(data)
    if (initial["measured_beam_receipt_sha256"]!=digest
            or initial["source_code_sha256"]!=hashlib.sha256((OLD/"contrast.py").read_bytes()).hexdigest()
            or initial["independent_historical_chart"]["sha256"]!=chart["sha256"]
            or initial["production_gain_band_deg"]!=b):
        raise ValueError("The original waveform-blind geometry dependency changed")
    trial=old.select(geos,b)
    for published,recreated in zip(initial["selected_rows"],trial,strict=True):
        if (published["group"]!=recreated["g"] or published["row"]!=recreated["row"]
                or published["start_pulse_index"]!=recreated["start"]
                or published["geometry_contrast_facilities"]!=len(recreated["pairs"])
                or sorted(map(int,published["column_bytes"]))!=recreated["columns"]):
            raise ValueError("The original geodetic pairing does not replay")
    return geos,trial,b,initial,chart


def candidates(original, geos, band):
    fixed={i:(x,xyz) for x in original for i,xyz in x["pairs"].items()}
    all_options=[]
    individual={i:{g["group"]:0 for g in geos} for i in fixed}
    for g in geos:
        row_width,col_width=g["chunk_shape"]
        nr,nc=g["array_shape"]
        previous=next(q for q in original if q["g"]==g["group"])
        indexed={i:xyz for i,xyz,_,_ in g["candidates"]}
        projected={}
        for i,(previous_row,xyz) in fixed.items():
            if i not in indexed or np.max(np.linalg.norm(xyz[:,None,:]-indexed[i][None,:,:],axis=-1).min(axis=1))>.001:
                continue
            ranges,angles,_=old.project(xyz,g["positions"],g["velocity"])
            projected[i]=xyz,ranges,angles,previous_row["g"]==g["group"]
        for start in range(g["first"]["rank"],nr-COUNT+1):
            end=start+COUNT
            if start//row_width!=(end-1)//row_width:
                continue
            previous_start=previous["start"]
            if start<previous_start+COUNT and end>previous_start:
                continue
            window=slice(start,end)
            additions={}
            for i,(xyz,ranges,angles,same) in projected.items():
                d=ranges[:,window]
                a=angles[:,window]
                look=a-g["steer"][window]
                clearance=float(np.min(np.minimum(look-band[0],band[1]-look)))
                if (clearance<0 or np.max(abs(d-d[0]))>old.MAX_MATCH_RANGE_M
                        or np.max(abs(a-a[0]))>old.MAX_MATCH_ANGLE_DEG):
                    continue
                lag=(d-g["origin"])/g["sample_spacing"]
                lo=int(np.floor(lag.min()))-old.SEARCH-2
                hi=int(np.ceil(lag.max()))+old.SEARCH+g["chirp"]+1
                if lo<0 or hi>=nc:
                    continue
                individual[i][g["group"]]+=1
                additions[i]=(xyz,lo//col_width,hi//col_width,clearance,same)
            if additions:
                all_options.append((g["group"],start,start//row_width,additions))
    # Preserve every early same-group replay when possible; each facility is counted once.
    left=set(fixed)
    used=[]
    while left:
        selected=None
        best=None
        for g,start,row,options in all_options:
            if any(q["g"]==g and q["row"]==row for q in used):
                continue
            same={i:v for i,v in options.items() if i in left and v[4]}
            possible=same or {i:v for i,v in options.items() if i in left
                              and not any(individual[i][a["g"]] for a in original if i in a["pairs"])}
            if not possible:
                continue
            merit=(bool(same),len(possible),sum(q[3] for q in possible.values()),-g,-start)
            if best is None or merit>best:
                best=merit
                selected=(g,start,row,possible)
        if selected is None:
            break
        g,start,row,d=selected
        columns=list(range(min(z[1] for z in d.values()),max(z[2] for z in d.values())+1))
        used.append({"g":g,"start":start,"row":row,"pairs":{i:z[0] for i,z in d.items()},"columns":columns,
                     "same_original_group_count":sum(z[4] for z in d.values())})
        left-=set(d)
    return used,{"original_facility_pairs":len(fixed),
                  "eligible_geometry_any_disjoint_row":sum(any(v.values()) for v in individual.values()),
                  "selected_disjoint_facility_pairs":len(fixed)-len(left),
                  "same_group_paired_facilities":sum(q["same_original_group_count"] for q in used),
                  "candidate_starts_by_group":{str(g["group"]):sum(x[0]==g["group"] for x in all_options) for g in geos},
                  "selected_disjoint_storage_rows":len(used)}


def summarize(data):
    return {k:{"min_median_max_db":np.quantile(column,[0,.5,1]).tolist(),"positive":int((column>0).sum())}
            for k,column in zip(METRICS,np.array(data).T,strict=True)}


def run(ocean):
    geos,baseline,band,locked,chart=fixed_geometry(ocean)
    wanted,choice=candidates(baseline,geos,band)
    print("Waveform-blind repeat geometry",choice,[(q["g"],q["row"],q["start"],len(q["pairs"])) for q in wanted],flush=True)
    if not wanted:
        dump("receipt.json",{"geometry":choice,"predecessor_lock_sha256":OLD_LOCK,
                             "waveform_received_bytes":0,"formal_scores_present":False})
        return
    by={g["group"]:g for g in geos}
    with ThreadPoolExecutor(4) as pool:
        verified=list(pool.map(lambda x:old.prove_row(by[x["g"]],x,band),baseline+wanted))
    n=len(baseline)
    orig,new=verified[:n],verified[n:]
    for expected,actual in zip(locked["selected_rows"],orig,strict=True):
        if ({int(k):v for k,v in expected["column_bytes"].items()}!=actual["stock"]
                or expected["pulse_utc"]!=actual["verified"]["pulse_utc"]):
            raise ValueError("Predecessor headers or chunk inventory disagreed")
    for a in orig:
        a0,a1=map(old.stamp,a["verified"]["pulse_utc"])
        for q in new:
            b0,b1=map(old.stamp,q["verified"]["pulse_utc"])
            if a0<=b1 and b0<=a1:
                raise ValueError("Measured acquisition intervals overlap")
    for group in (orig,new):
        seen=set()
        for item in group:
            if seen.intersection(item["pairs"]):
                raise ValueError("Duplicate paired facilities in same side")
            seen.update(item["pairs"])
    total=sum(sum(x["stock"].values()) for x in verified)
    budget_new=sum(sum(x["stock"].values()) for x in new)
    if total>CAP:
        raise ValueError("Original replay plus the disjoint wave plan exceeds the 5 MiB limit")
    record={"predecessor_lock_sha256":OLD_LOCK,"geometry":choice,"initial_windows":[x["verified"] for x in orig],
            "disjoint_windows":[x["verified"] for x in new],"ancestral_match_predicates":"unchanged",
            "new_waveform_bytes":budget_new,"combined_waveform_bytes":total,"max_waveform_bytes":CAP,
            "new_minus_old_intervals_overlap":False,
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "protocol_sha256":hashlib.sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "verified_before_any_ordinary_waveform_read":True}
    receipt_lock=dump("LOCK.json",record)
    print("Exact geometry/object lock",receipt_lock,"measured pulse window/echo bytes",total,flush=True)
    prior,prior_sha=old.load_record("borneo_3aed_facility_echo")
    if prior["pre_waveform_lock_sha256"]!=OLD_LOCK:
        raise ValueError("Predecessor result does not bind the old geometry")
    with ThreadPoolExecutor(4) as pool:
        readout=list(pool.map(lambda x:old.score(by[x["g"]],x),verified))
    for old_chunk,(_,repeat_chunk) in zip(prior["real_waveform"],readout[:n],strict=True):
        if [q["sha256"] for q in old_chunk["chunks"]]!=[q["sha256"] for q in repeat_chunk["chunks"]]:
            raise ValueError("Previously published baseline object digest did not reproduce")
    mapped=[[{i:v for i,v in zip(sorted(q["support"]),vals,strict=True)}
             for q,(vals,_) in zip(chunk,out,strict=True)] for chunk,out in ((orig,readout[:n]),(new,readout[n:]))]
    prev={i:x for item in mapped[0] for i,x in item.items()}
    this={i:x for item in mapped[1] for i,x in item.items()}
    nsites=sorted(this)
    a=np.array([prev[i] for i in nsites]); b=np.array([this[i] for i in nsites])
    receipts=[z for _,z in readout]
    result={"geometry":choice,"pre_waveform_lock_sha256":receipt_lock,"predecessor_receipt_sha256":prior_sha,
            "all_predecessor_waveforms_reverified":True,"all_predecessor_sites_recomputed":summarize(list(prev.values())),
            "paired_original_window":summarize(a),"paired_disjoint_window":summarize(b),
            "paired_disjoint_minus_original":summarize(b-a),
            "paired_metrics_positive_in_both":dict(zip(METRICS,((a>0)&(b>0)).sum(axis=0).tolist(),strict=True)),
            "old_waveform_receipts":receipts[:n],"new_waveform_receipts":receipts[n:],
            "replayed_original_bytes":total-budget_new,"genuinely_new_waveform_bytes":budget_new,
            "ordinary_ancillary_bytes":chart["body_bytes"]+sum(g["meta_body_bytes"] for g in geos)+sum(x["ancillary"] for x in verified),
            "raw_or_coordinates_written":False,"formal_scores_present":False}
    dump("receipt.json",result)
    print("Completed paired outcomes",json.dumps({k:v for k,v in result.items() if k.startswith("paired")}),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
