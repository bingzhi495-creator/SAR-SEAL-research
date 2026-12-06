"""Transfer Finland's locked stationary native-ground inversion onto the Baltic dual-AIS scene."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from pyproj import Geod, Transformer


HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OLD=BASE/"baltic_44a7_group1_blind_water"
PRIMARY=BASE/"baltic_44a7_group1_paired_identity"
DUAL=BASE/"baltic_44a7_dual_ais_fixed_score"
SECOND=BASE/"baltic_44a7_group1_second_ais"
FIT=BASE/"finland_native_peak_ground_inversion"
RADII=(120,200,240)
SPEEDS=(-2.0,0.0,2.0)
CLOCKS=("original_clock","alternative_clock")
ARMS=("original","matched_gate")
PRIMARY_BRANCH="original_clock/0.0"
GRID=250
EARTH=Geod(ellps="WGS84")
TO_GRID=Transformer.from_crs(32633,6933,always_xy=True)
TO_WGS=Transformer.from_crs(32633,4326,always_xy=True)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def stable(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def save(name,value):
    p=HERE/name
    body=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if p.exists() and p.read_bytes()!=body:
        raise ValueError(f"Fixed replay differs: {name}")
    if not p.exists():
        p.write_bytes(body)
    return file_hash(p)


def key(row):
    return tuple(row[2:5])


def proposal_groups(search,found,domain,origin):
    indices={}
    by_window=defaultdict(list)
    for cell,(start,bounds) in sorted(domain.items()):
        indices[cell]=(start,len(by_window[start]))
        by_window[start].append((cell,bounds))
    all_keys=defaultdict(list)
    for alarm in found:
        _,g,start,f,r,e,n=alarm
        if g!=search["G"]:
            raise ValueError("Proposal is from a different public acquisition group")
        cell=tuple(np.floor(np.asarray(TO_GRID.transform(e,n))/GRID).astype(int))
        registered,idx=indices[cell]
        if registered!=start:
            raise ValueError("Physical candidate lost its registered aperture")
        a,b,lo,hi=by_window[start][idx][1]
        if not (a<=r<=b and f in (np.arange(lo,hi+1)%64)):
            raise ValueError("Recorded proposal exceeds its actual searched frequency/range rectangle")
        all_keys[key(alarm)].append(idx)
    plans={s:dict(grid=[v[0] for v in b],limits=[v[1] for v in b],origin=origin) for s,b in by_window.items()}
    return plans,all_keys


def localize(search,fit,geo,prod,native,origin,domain,original_raw,arms):
    plans,groups=proposal_groups(search,original_raw,domain,origin)
    physical=fit["fit_native"]
    if (tuple(fit["SPEED"])!=SPEEDS or not np.array_equal(fit["SAMPLES"],np.linspace(25,225,5)) or
            fit["STEP"]!=250 or fit["N"]!=64):
        raise ValueError("The transferred model no longer has the fixed Finnish coordinate settings")
    # The inherited engine takes its distance sampling frequency from geo.FS. In
    # Baltic IW3 the calibrated archive uses 4*37.5347 MHz*4/15, not IW1's rate.
    physical_geo=type("NativeGeometry",(object,),{"C":geo.C,"FS":native["fs"],
                      "two_way":staticmethod(geo.two_way),"inverse":staticmethod(geo.inverse),
                      "xyz":staticmethod(geo.xyz)})
    base={}
    for rows in arms.values():
        for row in rows:
            k=key(row)
            if k not in base:
                base[k]=physical(row,plans,physical_geo,prod,native,k[0],groups[k])
    solutions={}
    evidence={}
    for arm,rows in arms.items():
        q=[]
        fits=[]
        for row in rows:
            _,g,s,f,r,e,n=row
            midpoint,hypotheses=base[key(row)]
            rep={"old_representative":TO_WGS.transform(e,n),
                 "native_rectangle_midpoint":geo.inverse(*midpoint)}
            measures={}
            for clock in CLOCKS:
                for speed,(point,cost) in zip(SPEEDS,hypotheses[clock],strict=True):
                    label=f"{clock}/{speed}"
                    rep[label]=geo.inverse(*point)
                    measures[label]=cost
            q.append((s,rep))
            fits.append(measures)
        names=list(q[0][1])
        loc={}
        for label in names:
            values=np.asarray([pos[label] for _,pos in q],dtype="<f8")
            old=np.asarray([pos["old_representative"] for _,pos in q])
            dm=EARTH.inv(*old.T,*values.T)[2]
            row=dict(peak_order_position_digest=sha256(values.tobytes()).hexdigest(),
                    old_to_representative_distance_m_min_median_max=np.quantile(dm,[0,.5,1]).tolist())
            if label in fits[0]:
                row["fit_cost_min_median_max"]=np.quantile([a[label] for a in fits],[0,.5,1]).tolist()
            loc[label]=row
        solutions[arm]=q
        evidence[arm]=dict(original_threshold_and_alert_count=len(rows),
            same_window_raw_cell_proposals_per_original_peak=dict(Counter(len(groups[key(row)]) for row in rows)),
            states=loc,original_same_window_peak_order_sha256=stable([key(row) for row in rows]))
    return solutions,evidence


def summarize_matches(m,rows,shared,moving,old_lookup,assign):
    out={}
    for r in RADII:
        overall=assign(m,r)
        dual=assign(m[shared],r)
        supporters={int(shared[i]):j for i,j in dual.items()}
        moving_only=assign(m[moving],r)
        old_match=old_lookup[r]
        out[r]=dict(total_matches=len(overall),moving_only_matches=len(moving_only),
            shared_matches_in_all_assignment=sum(i in overall for i in shared),
            shared_matches_in_dual_only_assignment=len(dual),
            all_assignment_distances_m=sorted(round(float(m[i,j]),6) for i,j in overall.items()),
            dual_only_assigned_distances_m=sorted(round(float(m[i,j]),6) for i,j in supporters.items()),
            common_reference_with_original=len(set(overall)&set(old_match)),
            common_reference_and_same_original_peak=sum(overall[i]==old_match[i] for i in set(overall)&set(old_match)))
    nearest=np.min(m,axis=1)
    return dict(by_radius=out,nearest_same_window_alarm_m_masked_sorted=
        sorted(round(float(v),6) for v in nearest if np.isfinite(v)),
        shared_nearest_same_window_alarm_m_sorted=sorted(round(float(nearest[i]),6)
                                                         for i in shared if np.isfinite(nearest[i])),
        references_with_no_same_window_alarm=int((~np.isfinite(nearest)).sum()))


def assess(search,prior,geo,src,archive,native,poly,grid,origin,domain,solutions,arms,replay,dual,second):
    previous=read(OLD/"ais.json")
    known,official,local=prior["refs"](geo,src,{1:(native,{k:grid[k] for k in domain},origin,poly)},archive)
    scope=official["official_AIS"]
    old=previous["sparse_reference_source"]
    equal=("source_url","sum_bytes_official_archive","crc32_of_public_csv","used_matching_local_zip")
    if any(scope[k]!=old["official_AIS"][k] for k in equal) or official["stats"][1]!=old["stats"]["1"]:
        raise ValueError("Official exact sparse reference membership differs")
    tracks,proof=second["public_projection"]()
    previous_second=read(SECOND/"receipt.json")
    fields=("projected_columns","stable_object_etag","projection_body_keyless_sha256","range_bodies_total_bytes")
    if any(proof[k]!=previous_second["projection"][k] for k in fields):
        raise ValueError("Alternate public AIS receiver bytes differ from prior receipt")
    separate=dual["secondary_refs"](tracks,geo,search,prior,native,domain,grid,
                                   src.EPOCH.timestamp()+native["t"],local["brackets"])
    rows=known[1]
    shared=[]
    difference=[]
    points=[]
    for i,(ident,s,t,bb,_) in enumerate(rows):
        position=dual["interp"](bb,t)
        points.append(position)
        m=separate.get(int(ident))
        if m is not None and m[0]==s and m[1]==t and m[3]==tuple(np.floor(np.asarray(geo.equal_area(*position))/GRID).astype(int)):
            shared.append(i)
            difference.append(EARTH.inv(*position,*dual["interp"](m[2],t))[2])
    if len(rows)!=5 or len(shared)!=1 or len(separate)!=1 or difference != [0.0]:
        raise ValueError("Anonymously matched dual-receiver member failed the original agreement check")
    moving=[i for i,q in enumerate(rows) if q[-1]>=prior["SPEED_KNOT"]]
    result={}
    for arm,declared in arms.items():
        projectors={}
        shape_=(len(rows),len(declared))
        preset=np.full(shape_,np.inf)
        labels=list(solutions[arm][0][1])
        for label in labels:
            projectors[label]=np.full(shape_,np.inf)
        for i,(_,s,_,_,_) in enumerate(rows):
            point=points[i]
            e,n=search["WGS_LOCAL"].transform(*point)
            for j,(start,loc) in enumerate(solutions[arm]):
                if start!=s:
                    continue
                preset[i,j]=np.hypot(e-declared[j][-2],n-declared[j][-1])
                for label,ll in loc.items():
                    projectors[label][i,j]=EARTH.inv(*point,*ll)[2]
        baseline = {r:replay["assignment"](projectors["old_representative"],r) for r in RADII}
        old_rule={r:replay["assignment"](preset,r) for r in RADII}
        for r,v in old_rule.items():
            if len(v)!=previous["blind_detector_associations"][arm]["all_reference_matches"][str(r)]:
                raise ValueError("Previously published UTM baseline failed to reproduce")
        result[arm]=dict(unchanged_alert_count=len(declared),
            original_reported_UTM_baseline=summarize_matches(preset,rows,shared,moving,baseline,replay["assignment"]),
            by_ground_rule={label:summarize_matches(m,rows,shared,moving,baseline,replay["assignment"])
                            for label,m in projectors.items()})
    return dict(public_official_audit=official,public_second_receiver_audit=proof,
        per_reference_clock="official interpolated midpoint after same reception dual confirmation check",
        official_strict_vessels=len(rows),official_moving_1kn=len(moving),dual_strict_vessels=len(shared),
        dual_common_source_offset_m=difference,peak_object_identity_verified=False,formal_confirmation=False,
        saved_alarm_or_contact_coordinates=False,primary_location_hypothesis=PRIMARY_BRANCH,arms=result)


def run(archive,chart):
    replay=runpy.run_path(str(PRIMARY/"study.py"))
    fit=runpy.run_path(str(FIT/"study.py"))
    dual=runpy.run_path(str(DUAL/"study.py"))
    second=runpy.run_path(str(SECOND/"check.py"))
    search=runpy.run_path(str(OLD/"study.py"))
    nor=runpy.run_path(str(search["OLD"]))
    original=read(OLD/"blind.json")
    paired=read(PRIMARY/"blind_replay.json")
    lock=save("protocol_lock.json",dict(protocol_sha256=file_hash(HERE/"PROTOCOL_ZH.md"),source_sha256=file_hash(Path(__file__)),
        model_geometry_sha256=file_hash(FIT/"study.py"),model_geometry_protocol_sha256=file_hash(FIT/"PROTOCOL_ZH.md"),
        original_detector_sha256=file_hash(OLD/"study.py"),original_blind_sha256=file_hash(OLD/"blind.json"),
        original_domain_sha256=file_hash(OLD/"prelock.json"),original_pair_identity_sha256=file_hash(PRIMARY/"blind_replay.json"),
        primary_hypothesis=PRIMARY_BRANCH,controlled_velocities_m_s=SPEEDS,guessed_aperture_or_truth_before_lock=False,
        gate_or_primary_alarm_selection_changed=False))
    holding=defaultdict(list)
    original_row=search["row_values"]
    def capture(*args):
        output=original_row(*args)
        holding["original"].extend(output[0])
        holding["matched_gate"].extend(output[1])
        return output
    def source_adapter(path,*args,**kwargs):
        if Path(path)==OLD/"study.py":
            return search|{"row_values":capture}
        return path_run(path,*args,**kwargs)
    def sealed_save(name,value):
        if name=="prelock.json":
            return save("wave_prelock.json",value|{"top_protocol_sha256":lock})
        if name=="blind_replay.json":
            for k in ("all_compressed_echo_bytes","original_echo_object_count","all_branch_alarms",
                      "branch_digest_sha256","original_and_gate_alarm_digest","fixed_coverage_km2"):
                if json.loads(json.dumps(value[k]))!=paired[k]:
                    raise ValueError(f"Independently repeated wave receipt differs in {k}")
            return save(name,value)
        if name=="pairing.json":
            return save("result.json",value)
        raise ValueError(f"Unexpected inherited write {name}")

    def after(sources,prior,geo,src,ordinary,native,prod,poly,grid,origin,domain,calls,previous):
        alerts={k:calls[k] for k in ARMS}
        if any([nor["dedup"](holding[k])[0]!=v for k,v in alerts.items()]) or (
                search["fingerprint"]((alerts["original"],alerts["matched_gate"]))!=original["blind_alarm_sha256"]):
            raise ValueError("Captured legal source proposals do not exactly reproduce final measurements")
        solutions,loc_receipts=localize(search,fit,geo,prod,native,origin,domain,holding["original"],alerts)
        loc_hash=save("location_lock.json",dict(blind_replay_sha256=file_hash(HERE/"blind_replay.json"),
             protocol_lock_sha256=lock,all_locations_frozen_before_AIS=True,
             no_resuppression_no_new_candidates=True,physical_method_sha256=file_hash(FIT/"study.py"),
             source_sampling_frequency_hz=native["fs"],chosen_fixed_support_km2=len(domain)*.0625,
             source_proposal_count={k:len(v) for k,v in holding.items()},arms=loc_receipts))
        print("Froze transfer locations",loc_hash,{k:len(v) for k,v in alerts.items()},flush=True)
        return {"localization_lock_sha256":loc_hash}|assess(search,prior,geo,src,ordinary,native,poly,grid,
                                                           origin,domain,solutions,alerts,replay,dual,second)
    p=replay["run"].__globals__
    path_run=runpy.run_path
    with patch.object(runpy,"run_path",source_adapter),patch.dict(p,{"save":sealed_save,"after_replay":after}):
        try:
            p["run"](archive,chart)
        except KeyError as error:
            if error.args!=("same_window_all",) or not (HERE/"result.json").is_file():
                raise
    now=read(HERE/"result.json")
    print(json.dumps({name:{k:now["arms"][name]["by_ground_rule"][k]["by_radius"]
                         for k in ("old_representative",PRIMARY_BRANCH)} for name in ARMS},sort_keys=True),flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("chart",type=Path)
    opts=cli.parse_args()
    run(opts.archive,opts.chart)
