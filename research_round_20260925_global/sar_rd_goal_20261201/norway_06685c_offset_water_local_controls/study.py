"""Measure paired one-bin and 3×3 incidental support on fixed shifted water controls."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DUAL = BASE / "norway_06685c_dual_aperture_motion_support"
FIXED = BASE / "norway_06685c_fixed_AIS_echo_response"
GRID = BASE / "norway_06685c_focused_clock_water"
BLIND = BASE / "norway_06685c_blind_OS_CFAR"
SALT = "06685c-shifted-water-v1"
MAX_SHELL = 16
SCALE = 250
N = 64
SHELL = ("750_to_1250_m", "above_1250_to_2500_m")


def sha(content):
    return sha256(content).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def commit(name,data):
    path=HERE/name
    body=(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=body:
            raise ValueError(f"Replay changes {name}")
    else:
        path.write_bytes(body)
    return sha(body)


def within_fixed_aperture(base,info,data,start,cells):
    study=base["M"]["STUDY"]
    points=cells[:,:,None]*SCALE+np.array([[[0,0,SCALE,SCALE],[0,SCALE,0,SCALE]]])
    lon,lat=study["INVERSE"].transform(points[:,0,:],points[:,1,:])
    time,axes,commands,width,guard,_,_=info["aperture"]
    p=data["production"]
    coeffs=study["CORE"]["altitude"](info["heights"],lon,lat)
    idx=np.arange(len(cells))
    xyz=lambda h:base["src"].GEO.xyz(lon,lat,h)
    ok,phase,lo,hi=study["span"](idx,np.full(len(cells),start),xyz,coeffs,p["orbit"],time,axes,
                               commands,p["carrier"],guard)
    lower,upper=width[6]
    return ok&(phase>=.5)&(lo["focus"]>=lower+.05)&(hi["focus"]<=upper-.05)


def translated(base,positions,delta):
    to_grid=base["M"]["TO_GRID"]
    inverse=base["M"]["STUDY"]["INVERSE"]
    return {t:{tuple(inverse.transform(*(np.asarray(to_grid.transform(*p))+delta))) for p in points}
            for t,points in positions.items()}


def folded_centre(base,w,geo,data):
    t=geo[w["g"]]["times"][w["start"]:w["start"]+N]
    d=t-t.mean()
    carrier = w["carrier"]
    return -2*carrier/base["src"].C*(w["models"]["moving"][0]@d)/(d@d)*N*data["packets"][w["g"]][0]["pri"]


def collides(base,trial,anchors,geo,data):
    a=trial["start"]
    f=folded_centre(base,trial,geo,data)
    for other in anchors:
        b=other["start"]
        lo,hi=max(a,b),min(a+N,b+N)
        if other["g"]!=trial["g"] or lo>=hi:
            continue
        delta=(f-folded_centre(base,other,geo,data)+32)%64-32
        r=trial["models"]["moving"][0][lo-a:hi-a]
        q=other["models"]["moving"][0][lo-b:hi-b]
        if abs(delta)<=3 and np.min(abs(r-q))/trial["dr"]<=4:
            return True
    return False


def sample(dual,base,data,geo,track,original):
    ordered=sorted(original,key=lambda x:(x[0],x[2]["start"],x[1]))
    anchors=[w for _,_,w,_ in ordered]
    chosen=[]
    seen=set()
    diagnostic=Counter()
    for group,key,anchor,_ in ordered:
        start=anchor["start"]
        part=geo[group]
        times=part["times"][start:start+N]
        middle=float(times.mean())
        mid=np.asarray(base["M"]["interpolated"](track[key],middle,30.)[0])
        bank=np.array(sorted(part["cells"][SCALE]["focus_6_shared"]),dtype=int)
        centres=bank*SCALE+SCALE/2
        distances=np.linalg.norm(centres-mid,axis=1)
        for shell,keep in enumerate(((distances>=750)&(distances<=1250),(distances>1250)&(distances<=2500))):
            cells,where=bank[keep],centres[keep]
            tag=SHELL[shell]
            diagnostic[tag+"_nominal_water_points"]+=len(cells)
            if not len(cells):
                continue
            eligible=within_fixed_aperture(base,part,data,start,cells)
            diagnostic[tag+"_same_window_geometry"]+=int(eligible.sum())
            candidates=[]
            for cell,p in zip(cells[eligible],where[eligible],strict=True):
                label=(group,start,*map(int,cell))
                if label in seen:
                    continue
                offset=translated(base,track[key],p-mid)
                checks=[base["M"]["interpolated"](offset,t,30.) for t in (times[0],middle,times[-1])]
                if any(v is None or base["M"]["cell_at"](v[0],SCALE)!=tuple(cell) for v in checks):
                    diagnostic["translated_bracket_fail"]+=1
                    continue
                simulated=dual["pack_window"](base,data,geo,offset,group,start)
                if simulated is None:
                    diagnostic["guarded_interpolation_fail"]+=1
                    continue
                if collides(base,simulated,anchors,geo,data):
                    diagnostic["anchor_native_collision_rejected"]+=1
                    continue
                rank=sha(f"{SALT}|{group}|{start}|{label[2]}|{label[3]}".encode())
                candidates.append((rank,label,simulated))
            for _,label,win in sorted(candidates)[:MAX_SHELL]:
                seen.add(label)
                chosen.append((shell,win))
    return chosen,dict(diagnostic)


def grouped_windows(all_windows):
    result={}
    for g in sorted({g for g,_ in all_windows}):
        ends=-1
        k=-1
        for start in sorted(set(begin for group,begin in all_windows if group==g)):
            if start>=ends:
                k+=1
            ends=start+N
            result[(g,start)]=(g,k)
    return result


def check_prior(dual,base,tiles,data,samples):
    visits=[(g,key,dual["score"](base,tiles,primary,data),None) for g,key,primary,_ in samples]
    old=read(DUAL/"audit.json")["metrics"]
    latest=dual["summarize"](visits)
    for k in ("exact","local_3x3"):
        actual,expected=latest[k]["original"],old[k]["original"]
        for f in ("eligible_encounters","known_keys_with_support","supported_encounters",
                  "encounters_exceeding_every_equal_window_control"):
            if actual[f]!=expected[f]:
                raise ValueError("Prior named sparse original scope did not reproduce")
        np.testing.assert_allclose(actual["signed_OS_contrast_db_min_median_max"],
                                   expected["signed_OS_contrast_db_min_median_max"],rtol=0,atol=1e-9)
        for name,q in actual["moving_minus_comparison_db_min_median_max"].items():
            np.testing.assert_allclose(q,expected["moving_minus_comparison_db_min_median_max"][name],rtol=0,atol=1e-9)
    return latest


def measure(dual,base,chosen,cache,data):
    prepared={}
    rows=[]
    src=base["src"]
    for shell,w in chosen:
        g=w["g"]
        k=(g,w["start"],w["yr"],w["xr"])
        if k not in prepared:
            h=data["packets"][g][0]
            iq=base["iq_frame"](cache,g,w["start"],w["yr"],w["xr"])
            t=np.arange(round(src.FS*h["tx_pulse_length"]))/src.FS
            chirp=np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(len(t))
            rc,_,proof=src.API["SWANSEA"]["compress"](iq,chirp)
            prepared[k]=rc,proof
        rc,proof=prepared[k]
        lag,phase=w["models"]["moving"]
        values=dual["surface"](rc,w["xr"][0]*1481,lag,phase,w["carrier"],w["origin"],w["dr"],src.C)
        verdict=[]
        contrast=[]
        for local in (False,True):
            target=dual["find"](values,0,0,local)
            null=[dual["find"](values,l,d,local) for l,d in dual["CONTROL"]]
            db=float(10*np.log10(target))
            contrast.append(db)
            verdict.append(db>=dual["GATE_DB"] and target>max(null))
        rows.append((g,w["start"],shell,*verdict,*contrast))
    return rows,dict(unique_range_compressions=len(prepared),
        direct_filter_relative_error=max([p["direct_time_relative_error"] for _,p in prepared.values()],default=None),
        FFT_energy_relative_error=max([p["relative_parseval_error"] for _,p in prepared.values()],default=None))


def aggregate(rows):
    modes=Counter((a,b) for _,_,_,a,b,_,_ in rows)
    n=len(rows)
    left=modes[(True,False)]+modes[(True,True)]
    right=modes[(False,True)]+modes[(True,True)]
    return dict(trials=n,exact_pass=left,local_3x3_pass=right,
                both_pass=modes[(True,True)],exact_only=modes[(True,False)],
                local_3x3_only=modes[(False,True)],neither=modes[(False,False)],
                exact_observed_rate=left/n if n else None,local_3x3_observed_rate=right/n if n else None)


def main(raw,hist):
    dual=runpy.run_path(str(DUAL/"replay.py"))
    base=runpy.run_path(str(FIXED/"measure.py"))
    nor=runpy.run_path(str(BLIND/"detect.py"))
    m=base["M"]
    src=base["src"]
    cache=raw.resolve(strict=True)
    if cache.name!="private" or cache.parent.name!="norway_rd_search":
        raise ValueError("Read only the named ordinary original public RFInject cache")
    read_now=src.SOURCE.read
    with patch.object(src.SOURCE,"read",lambda *a,**k:base["transient_retry"](read_now,*a,**k)):
        zone,extent,_=m["old_regions"](hist)
        track,ais=nor["retry"](m["acquire"],extent)
        data=base["geometry_retry"]()
        _,keys=m["historic_keys"](track,zone,data["packets"])
        geo,geometry_receipts=m["cells_and_times"](data,read(GRID/"audit.json"))
        targets,prior_blocks,old_plan=dual["plan"](base,data,track,keys,geo)
        prior=read(DUAL/"prelock.json")
        if prior["anonymous_storage_plan_sha256"]!=old_plan["anonymous_storage_plan_sha256"] or len(prior_blocks)!=32:
            raise ValueError("Old known original positions, time or raw support do not reproduce the prior plan")
        controls,admission=sample(dual,base,data,geo,track,targets)
        needed=set(prior_blocks)
        for _,w in controls:
            needed.update((w["g"],y,x) for y in w["yr"] for x in w["xr"])
        todo=sorted(needed)
        if not controls or len(todo)>80:
            raise ValueError("No eligible control or original+control wave budget would exceed 80 existing blocks")
        lock=commit("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
            prior_known_geometry_plan_sha256=prior["anonymous_storage_plan_sha256"],
            selected_controls=len(controls),by_shell={SHELL[i]:sum(s==i for s,_ in controls) for i in (0,1)},
            source_block_count=len(todo),old_source_blocks=len(prior_blocks),selection_diagnostics=admission,
            anonymous_storage_plan_sha256=sha(json.dumps(todo,separators=(",",":")).encode()),
            wave_read_before_commit=False))
        print("Fixed shifted water and original targets committed.",len(controls),len(todo),flush=True)
        previous=read(DUAL/"audit.json")
        old_hash=sha("".join(sha(nor["cache_tile"](cache,g,y,x).read_bytes()) for g,y,x in prior_blocks).encode())
        if old_hash!=previous["verified_original_public_wave_source"]["opaque_read_commitment"]:
            raise ValueError("Original cohort's official waveform-cache fingerprint changed")
        waves,source=dual["wave"](base,nor,cache,todo)
    known=check_prior(dual,base,waves,data,targets)
    rows,checks=measure(dual,base,controls,waves,data)
    shell={tag:aggregate([row for row in rows if row[2]==i]) for i,tag in enumerate(SHELL)}
    components=grouped_windows([(r[0],r[1]) for r in rows]+[(g,w["start"]) for g,_,w,_ in targets])
    grouped=defaultdict(list)
    for r in rows:
        g,k=components[r[:2]]
        grouped[f"group_{g}_component_{k+1}"].append(r)
    result=dict(prelock_sha256=lock,original_known_reference_scope_reproduced=known,
        total_control_trial_results=aggregate(rows),control_trial_results_by_shell=shell,
        control_trial_results_by_pulse_overlap={k:aggregate(v) for k,v in grouped.items()},
        separate_native_apertures=len({r[:2] for r in rows}),overlapping_window_components=len(grouped),
        actual_AIS_receipt=ais,ordinary_wave_source=source,public_geometry_bytes=sum(x["bytes"] for x in geometry_receipts),
        prior_original_object_digest_reproduced=old_hash,control_numerics=checks,
        complete_background_truth=None,control_identities_known=False,formal_confirmation_scored=False,
        source_positions_or_raw_samples_saved=False)
    print("Shifted control aggregates",result["total_control_trial_results"],"components",len(grouped),flush=True)
    put=commit("audit.json",result)
    print(put,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_original_raw_cache",type=Path)
    parser.add_argument("ordinary_two_historical_geometries",type=Path)
    a=parser.parse_args()
    main(a.ordinary_original_raw_cache,a.ordinary_two_historical_geometries)
