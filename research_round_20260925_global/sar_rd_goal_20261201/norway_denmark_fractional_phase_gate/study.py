"""Apply fixed fractional phase scores to admitted Norwegian and Danish public RD peaks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from scipy.signal import fftconvolve
from zstandard import ZstdDecompressor

from phase import CUTOFF, HALF_CENTRE_GAP, N, PHASE_BRANCHES, WINDOW, fractional_phase


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
NORWAY = PUBLIC / "norway_06685c_civil_fixed_filters"
DENMARK = PUBLIC / "baltic_44a7_cross_group_alarm_union"
ARMS = ("published_background", *PHASE_BRANCHES)


def read(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def save(output, name, record):
    return runpy_save(name, record, output)


runpy_save = runpy.run_path(str(DENMARK / "study.py"))["save"]


def record_protocol(output, scene, original_record):
    return save(output, "protocol_lock.json", dict(scene=scene,
                protocol_sha256=file_hash(HERE / "PROTOCOL_ZH.md"),
                study_sha256=file_hash(Path(__file__)),
                phase_sha256=file_hash(HERE / "phase.py"),
                published_prior_record_sha256=file_hash(original_record),
                phase_cutoff=float(CUTOFF), weighted_half_separation_pulses=float(HALF_CENTRE_GAP),
                before_ordinary_waveform_and_AIS=True, formal_confirmation_scored=False))


def filter_rows(candidates, scores, phase_values=None):
    output = {arm:[] for arm in ARMS}
    output["published_background"] = candidates
    for row in candidates:
        vals = scores[row[1:5]]
        if phase_values is not None and abs(vals["integer_bin"] - phase_values[row[1:5]]) > 1e-7:
            raise ValueError("The original signed consistency and fixed integer comparison differ")
        for arm in PHASE_BRANCHES:
            if vals[arm] >= CUTOFF:
                output[arm].append(row)
    return output


def phase_counts(bases, scores, variants, fingerprint, area):
    offsets = np.array([scores[row[1:5]]["offset_bins"] for row in bases])
    return dict(published_candidate_count=len(bases), area_km2=area,
                nonzero_offsets=int(np.count_nonzero(offsets)),
                absolute_offset_bins_quantiles=dict(zip(("q25","median","q75","q90"),
                    np.quantile(np.abs(offsets),(.25,.5,.75,.9)).tolist(),strict=True)),
                variants={arm:dict(alarms=len(rows), alarms_per_km2=len(rows)/area,
                                  sha256=fingerprint(rows)) for arm,rows in variants.items()},
                changes_from_integer={
                    arm:dict(integer_removed=len(set(variants["integer_bin"])-set(variants[arm])),
                             integer_restored=len(set(variants[arm])-set(variants["integer_bin"])))
                    for arm in ("physical_sign","opposite_sign")})


def matched_changes(sets, arms, radius):
    base = sets["published_background"]
    integer = sets["integer_bin"]
    return {arm:dict(matched=len(pairs),
                       original_identity_lost=len(base.keys()-pairs.keys()),
                       original_identity_gained=len(pairs.keys()-base.keys()),
                       original_identity_same_alarm=sum(arms["published_background"][base[k]]==arms[arm][pairs[k]]
                                                        for k in base.keys()&pairs.keys()),
                       integer_lost_reference_recovered=len((base.keys()-integer.keys())&pairs.keys()),
                       integer_reference_lost=len(integer.keys()-pairs.keys()),
                       best_match_radius_m=radius)
            for arm,pairs in sets.items()}


def norway(data, output):
    raw = (data / "norway_rd_search" / "private").resolve(strict=True)
    previous = runpy.run_path(str(NORWAY / "compare.py"))
    detector = previous["BLIND"]
    old = previous["OLD"]
    signal = previous["SIGNAL"]
    prev_lock = read(NORWAY / "lock.json")
    stored, regime = read(old / "blind.json"), read(old / "prelock.json")
    protocol = record_protocol(output, "norway_06685c", NORWAY / "lock.json")
    scores = {}
    measure = signal["measure_one"]

    def collect(rc, start, k, r, disk_r, disk_f):
        result = measure(rc,start,k,r,disk_r,disk_f)
        # Collector key includes the original group in the detector callback below.
        scores[group[0],start,k,r] = fractional_phase(rc[start:start+N,r],k,window=signal["HANN"][:,0])
        return result

    group = [None]
    original_scan = detector["detect_group"]

    def mark_group(g, *args):
        group[0] = g
        return original_scan(g,*args)

    with (patch.dict(signal, {"measure_one":collect}),
          patch.dict(detector, {"detect_group":mark_group})):
        initial, geometry, original, source, measures = previous["reap"](raw,stored,regime)
    published = previous["admit"](original,measures)
    base = published["range_os_at_same_doppler"]
    digest = previous["digest"]
    if not all(digest(rows)==prev_lock["variants"][arm]["digest"] for arm,rows in published.items()):
        raise ValueError("One of the previously published fixed branches changed")
    arms = filter_rows(base,scores,{key:value[1]["phase_same_bin"] for key,value in measures.items()})
    if digest(arms["integer_bin"]) != prev_lock["variants"]["same_range_and_phase"]["digest"]:
        raise ValueError("The directly recomputed integer-phase outcome changed")
    blind = save(output,"blind.json",dict(protocol_sha256=protocol, source=source,
                 pre_reference=True, **phase_counts(base,scores,arms,digest,regime["area_km2"])))
    print("Norway blind fixed candidates",{k:len(v) for k,v in arms.items()},flush=True)
    dist, civil, ais, registry = previous["attach"](raw,initial,geometry,original)
    ais.pop("sha256",None)
    ais.pop("bytes",None)
    lookup = {r:i for i,r in enumerate(original)}
    by_radius = {}
    for radius in (120,200,240):
        sets = {}
        for arm,rows in arms.items():
            subset = np.asarray([lookup[row] for row in rows],dtype=int)
            i,j = previous["assignment"](dist[subset],radius)
            sets[arm] = dict(zip(j,i,strict=True))
        record = matched_changes(sets,arms,radius)
        for arm, pairs in sets.items():
            loc = pairs.get(civil)
            d = dist[lookup[arms[arm][loc]],civil] if loc is not None else None
            record[arm]["independently_verified_civil_matched"] = loc is not None
            record[arm]["civil_matched_distance_m"] = d
        fixed_old = read(NORWAY/"results.json")["by_rule"]
        for arm,old_arm in (("published_background","range_os_at_same_doppler"),
                            ("integer_bin","same_range_and_phase")):
            prior = fixed_old[old_arm][str(radius)]
            assert record[arm]["matched"] == prior["all_known_refs_matched"]
            assert record[arm]["independently_verified_civil_matched"] == prior["registry_confirmed_matched"]
            assert abs(record[arm]["civil_matched_distance_m"]-prior["registry_confirmed_distance_m"]) < 1e-6
        by_radius[radius] = record
    save(output,"results.json",dict(blind_sha256=blind,total_known_refs=4,
         official_query_without_response_envelope=ais, official_registry=registry, by_radius=by_radius,
         formal_confirmation_scored=False, raw_or_coordinates_persisted=False))
    print("Norway official matched",
          {r:{a:x["matched"] for a,x in arms_.items()} for r,arms_ in by_radius.items()},flush=True)


def danish_row(src,native,start,x,sizes):
    sy,sx = native["block_shape"]
    row,i = divmod(start,sy)
    traces,receipts = [],[]
    for col in range(x,x+3):
        length=sizes[row,col]
        raw,proof=src.read(native["base"]+f"echo/c/{row}/{col}",length,class_="public_iw3_clean_echo")
        digest=sha256(raw).hexdigest()
        if proof["http"]!=200 or proof["bytes"]!=length or proof["sha256"]!=digest:
            raise ValueError("Publisher raw response is incomplete")
        decoded=np.frombuffer(ZstdDecompressor().decompress(raw,max_output_size=8*sy*sx),
                              dtype="<c8").reshape(sy,sx)
        traces.append(decoded[i:i+N,:min(sx,native["cols"]-col*sx)])
        receipts.append((row,col,length,digest))
    iq=np.hstack(traces).astype(np.complex128)
    if iq.shape[0]!=N or not np.isfinite(iq).all() or not np.all(np.any(iq!=0,axis=1)):
        raise ValueError("Window contains an unavailable pulse")
    t=np.arange(native["chirp"])/native["fs"]
    q=native["q"]
    tx=np.exp(2j*np.pi*(q["tx_pulse_start_freq"]*t+q["tx_ramp_rate"]*t*t/2))/np.sqrt(len(t))
    rc=fftconvolve(iq,tx[None,::-1].conj(),axes=1,mode="valid")
    samples=((0,0),(31,rc.shape[1]//2),(63,rc.shape[1]-1))
    direct=max(abs(rc[a,b]-np.vdot(tx,iq[a,b:b+len(tx)])) for a,b in samples)
    tapered=rc*WINDOW[:,None]
    power=abs(np.fft.fftshift(np.fft.fft(tapered,axis=0,norm="ortho"),axes=0))**2
    energy=np.sum(abs(tapered)**2)
    if direct/np.max(abs(rc))>1e-10 or abs(np.sum(power)-energy)/energy>1e-12:
        raise ValueError("Range-compression or FFT check differs")
    return rc,power,receipts


def denmark_group(g, search, detector, source, plans, folder):
    _,src,native,_,_,_,sizes = source
    search["row_values"].__globals__["G"] = g
    baseline,gated,measured,receipts=[],[],{},[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for x,domain,_,starts,objects,_ in plans:
            base = x * native["block_shape"][1]
            jobs = {s:pool.submit(danish_row,src,native,s,x,sizes) for s in starts}
            for s,job in jobs.items():
                rc,power,proof=job.result()
                a,b,_=search["row_values"](detector,x,s,power,domain,native)
                baseline.extend(a)
                gated.extend(b)
                receipts.extend(proof)
                for row in b:
                    k,r=row[3:5]
                    measured[row[1:5]]=fractional_phase(rc[:,r-base],k)
    a,a_counts=detector["dedup"](baseline)
    b,b_counts=detector["dedup"](gated)
    old=read(folder/"blind.json")
    if g==1:
        exact=(old["blind_alarm_sha256"],old["baseline_original"],old["with_8dB_matched_range_gate"])
        former_objects=old["measured_Wave_objects"]
    else:
        exact=(old["joint_alarm_digest"],old["joint_original_counts"],old["joint_gate_counts"])
        former_objects=[item for stripe in old["stripe_measurement"].values() for item in stripe["objects"]]
    assert (search["fingerprint"]((a,b)),a_counts,b_counts)==exact
    assert sorted(receipts)==[tuple(v) for v in sorted(former_objects)]
    return filter_rows(b,measured),measured,dict(objects=len(receipts),bytes=sum(q[2] for q in receipts),
                                               original_alert_lock=exact[0],bytes_and_sha_verified=True)


def danish_match(g, search, prior, pair, source, geometry, archive, branches, archived_results):
    geo,src,n,poly,grid,origin,_=source
    refs,receipt,_=prior["refs"](geo,src,{g:(n,{c:grid[c] for c in geometry},origin,poly)},archive)
    rows=refs[g]
    moving=[i for i,row in enumerate(rows) if row[-1]>=prior["SPEED_KNOT"]]
    matrix={arm:np.full((len(rows),len(calls)),np.inf) for arm,calls in branches.items()}
    for i,(_,start,t,bracket,_) in enumerate(rows):
        a,b,lo,hi=bracket
        east,north=search["WGS_LOCAL"].transform(*(lo+(hi-lo)*(t-a)/(b-a)))
        for arm,calls in branches.items():
            for j,(_,gg,ss,_,_,x,y) in enumerate(calls):
                if (gg,ss)==(g,start):
                    matrix[arm][i,j]=np.hypot(east-x,north-y)
    report={}
    for name,select in (("all",list(range(len(rows)))),("moving_at_least_1_kn",moving)):
        by_radius={}
        for r in (120,200,240):
            sets={arm:{select[i]:j for i,j in pair["assignment"](item[select],r).items()}
                  for arm,item in matrix.items()}
            old=archived_results[str(g)][name]["radii"][str(r)]
            prior_count=old["matched_gate_pairs"]
            change=matched_changes(sets,branches,r)
            if change["published_background"]["matched"]!=prior_count:
                raise ValueError("Published reference pairing count changed")
            by_radius[r]=change
        report[name]=dict(reference_count=len(select), by_radius=by_radius)
    return dict(official_archive=receipt, branches=report)


def denmark(data, output):
    old=runpy.run_path(str(DENMARK/"study.py"))
    search=runpy.run_path(str(old["G1"]/"study.py"))
    extend=runpy.run_path(str(old["G4"]/"study.py"))
    prior=runpy.run_path(str(search["EARLIER"]/"study.py"))
    detector=runpy.run_path(str(search["OLD"]))
    pair=runpy.run_path(str(PUBLIC/"baltic_44a7_group1_paired_identity"/"study.py"))
    cache=data/"independent_pass_inventory"/"catalog_cache"
    protocol=record_protocol(output,"denmark_44a7_groups1_4",DENMARK/"lock.json")
    waves,plans,geometry,_,verified=old["plan_sources"](search,extend,prior,detector,cache/"ocean.json")
    scores,branches={},{}
    for g,folder in ((1,old["G1"]),(4,old["G4"])):
        branch,measure,source=denmark_group(g,search,detector,waves[g],plans[g],folder)
        branches[g]=branch
        scores[g]=dict(source=source, verified_domain=verified[g],
                       **phase_counts(branch["published_background"],measure,branch,search["fingerprint"],
                                      len(geometry[g])*.0625))
        print("Denmark blind group",g,{k:len(v) for k,v in branch.items()},flush=True)
    blind=save(output,"blind.json",dict(protocol_sha256=protocol, pre_reference=True, groups=scores))
    fixed={}
    first=read(old["G1"]/"ais.json")["blind_detector_associations"]["matched_gate"]
    fixed["1"]={
        a:dict(radii={r:dict(matched_gate_pairs=v) for r,v in first[label].items()})
        for a,label in (("all","all_reference_matches"),("moving_at_least_1_kn","moving_reference_matches"))}
    fixed["4"]=read(old["G4"]/"ais.json")["interpreted_reference_scope"]["union"]
    report={g:danish_match(g,search,prior,pair,waves[g],geometry[g],cache/"aisdk-2024-10-26.zip",
                           branches[g],fixed) for g in (1,4)}
    save(output,"results.json",dict(blind_sha256=blind, groups=report, formal_confirmation_scored=False,
                                     raw_or_coordinates_persisted=False))
    print("Denmark exact official references compared.",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",choices=("norway","denmark"))
    parser.add_argument("data",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    out=args.output or HERE/args.scene
    if out.exists() and any((out/name).exists() for name in ("blind.json","results.json")):
        raise FileExistsError(f"Use a fresh replay directory: {out.name}")
    out.mkdir(exist_ok=True,parents=True)
    {"norway":norway,"denmark":denmark}[args.scene](args.data,out)


if __name__=="__main__":
    main()
