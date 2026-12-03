"""Replay disjoint raw-pulse split confidence over the historical seven-burst IW domain."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / n) for n in ("october_tops_window_transfer", "norway_aperture_compare")]
from transfer_windows import anchor_centers, read, sample_power, save
from projector import C, geometry

INDICES = np.arange(2, 83, 4)
QUARTET = 4
BUDGETS = (13, 56, 280)
RADII = (120, 200, 240)
CHANNELS = ("all85", "four_power_mean", "half_score_mean", "half_score_min", "half_opposite_min")
OUTPUTS = ("lock.json", "results.json")
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)


def check_lattice(centres, packet_times, packet_indices):
    centers = np.asarray(centres, dtype=float)
    starts = np.arange(0, len(packet_times) - 63, 16)
    if centers.shape != (85,) or starts.shape != centers.shape:
        raise ValueError("Original measured 85-window timing is required")
    if (len(packet_indices) != len(packet_times) or not np.all(np.diff(packet_indices) == 1)
            or not np.all(np.diff(packet_times) > 0)):
        raise ValueError("Packet sequence is not contiguous")
    if not np.array_equal(centers, (packet_times[starts] + packet_times[starts + 63])/2):
        raise ValueError("The original centers do not match the measured packet clock")
    if not np.all(packet_indices[starts[INDICES[:-1]] + 63] < packet_indices[starts[INDICES[1:]]]):
        raise ValueError("The proposed windows share a raw pulse")


def select_quartets(valid, distance):
    joint_support = np.lib.stride_tricks.sliding_window_view(valid, QUARTET, axis=1).all(axis=-1)
    sum_distance = np.lib.stride_tricks.sliding_window_view(distance, QUARTET, axis=1).sum(axis=-1)
    choice = np.argmin(np.where(joint_support, sum_distance, np.inf), axis=1)
    return choice, joint_support.any(axis=1)


def split_power(points, spectrum, centers, cfg, orbit, anchors, pri, time_zero, previous):
    """Use the same four windows at all four subpoints, then average each physical pair."""
    if points.shape != (4, len(previous), 3) or anchors.shape != (2, len(centers)):
        raise ValueError("The historical four-subpoint plane and anchored time support are required")
    assert spectrum.shape[0] == len(centers)
    # Match the boundaries of the actual column sets used by anchor_centers.
    anchor_columns = np.arange(300, spectrum.shape[2] - 300, 11)
    near, far = np.array_split(anchor_columns, 2)
    range_split = 0.5 * (near[-1] + far[0])
    observations = np.stack([previous.copy() for _ in range(4)])
    complete = np.zeros(len(previous), dtype=bool)
    firsts = np.zeros(len(centers) - QUARTET + 1, dtype=int)
    true_wrong_close, control_locations = 0, 0
    for i in range(0, len(previous), 768):
        take = slice(i, i+768)
        loc = points[:, take].transpose(1, 0, 2)
        t, f = geometry(loc.reshape(-1, 3), centers, time_zero, orbit, cfg["carrier_hz"])
        cols = (t - cfg["physical_range_origin_s"]) * cfg["fs"]
        power, valid = sample_power(spectrum, f, cols, pri)
        flipped, _ = sample_power(spectrum, -f, cols, pri)
        n = len(loc)
        dims = (n,4,len(centers))
        joint = valid.reshape(dims).all(axis=1)
        zone = (cols.mean(axis=1) >= range_split).astype(int)
        distance = abs(f - anchors[zone]).reshape(dims).mean(axis=1)
        first, use = select_quartets(joint, distance)
        complete[take] = use
        if not use.any():
            continue
        firsts += np.bincount(first[use], minlength=len(firsts))
        window = first[use,None] + np.arange(QUARTET)
        center = np.take_along_axis(power.reshape(dims).mean(axis=1)[use], window, axis=1)
        opposite = np.take_along_axis(flipped.reshape(dims).mean(axis=1)[use], window[:,2:], axis=1)
        observations[:, take][:, use] = np.stack((center.mean(axis=1), center[:,:2].mean(axis=1),
                                                  center[:,2:].mean(axis=1), opposite.mean(axis=1)))
        actual = np.take_along_axis(f.reshape(dims)[use], window[:,None,2:], axis=2)
        sep = np.abs((2. * actual * pri + .5) % 1. - .5) * spectrum.shape[1]
        true_wrong_close += int((sep < 1.).sum())
        control_locations += sep.size
    if not (np.isfinite(observations).all() and np.all(observations > 0.)):
        raise ValueError("Expected positive finite measured or original fallback power")
    return observations, complete, dict(quartet_start_histogram=firsts.tolist(), range_split_column=float(range_split),
                                         physical_support_cells=int(complete.sum()),
                                         total_valid_cells=len(complete), later_points_checked=control_locations,
                                         later_points_sign_diff_below_one_fft_bin=true_wrong_close)


def scores_classic(fields, mask, core, safe, ring_sum, score_grid):
    count = ring_sum(mask.astype("i4"))
    return fused(np.stack([score_grid(field, mask, core, count) for field in fields]), core, safe)


def scores_neural(fields, core, safe, models, normalizer):
    ys, xs = np.nonzero(core)
    scores = np.full((len(fields), *core.shape), -np.inf)
    for j, field in enumerate(fields):
        windows = np.lib.stride_tricks.sliding_window_view(field, (3,3))
        for first in range(0,len(ys),16384):
            r,c = ys[first:first+16384], xs[first:first+16384]
            patches = normalizer.relative(windows[r-1,c-1])
            scores[j,r,c] = np.mean([normalizer.scores(net, patches) for net in models], axis=0)
    return fused(scores,core,safe)


def fused(scores, core, safe):
    old,power,first,last,reverse = scores
    def report(values):
        return np.where(safe,values,old)
    average = np.full(core.shape,-np.inf)
    average[core] = (first[core]+last[core])/2
    return (old,report(power),report(average),report(np.minimum(first,last)),report(np.minimum(first,reverse)))


def fingerprint(arms):
    digest=sha256()
    for name,all_points in sorted(arms.items()):
        digest.update(name.encode("ascii"))
        digest.update(all_points.astype("<f8").tobytes())
    return digest.hexdigest()


def build(project, data, work):
    from search import domain_geometry, ring_sum, score_grid, suppress
    from shapely.geometry import shape
    from shapely.ops import unary_union
    sys.path.insert(0,str(project/"october_independent_pass"))
    from map_pass import roster,centres,geo,read_orbit
    sys.path.insert(0,str(PUBLIC/"finnish_independent_sea"))
    from blind import frozen_models

    official = data/"october_independent_pass/private"
    timing = data/"october_echo_intake/private"
    baseline = read(project/"october_independent_pass/domain.json")
    prior_lock = read(PUBLIC/"october_tops_window_transfer/lock.json")
    orbit = read_orbit(official/read(project/"october_independent_pass/geocheck.json")["orbit_product"])
    mapping,ocean = roster()
    relative,networks,thresholds = frozen_models(project,data)
    nets = networks["sea_background"]
    cutoff = thresholds["sea_background_rd"]["source"]
    prior_models = read(project/"october_model_transfer/registration.json")["model_parameter_digests"]["sea_background"]
    model_ids = {str(seed):relative.receipt(net) for seed,net in zip(relative.SEEDS,nets,strict=True)}
    if model_ids != prior_models:
        raise ValueError("Frozen model digests differ from the ordinary registration")
    xmls = {p.parent.name[-4:]:p for p in sorted(official.glob("official_xml/*/annotation_vv.xml"))}

    peaks = defaultdict(list)
    domains,clocks,groups = {},{},{}
    core_total=0
    for visit in baseline["parts"]:
        group=visit["group"]
        source=timing if group==1 else timing/"groups"/str(group)
        packets=read(source/"timing.json")
        clock=read(source/f"power_clock_{group}.json")
        centers=np.array(clock["centres_s"])
        pri=clock["pri_s"]
        clocks[group]=clock["rank_swst_s"]
        epoch = datetime.fromisoformat(clock["epoch_utc"])
        clock_origin = (epoch-GPS_EPOCH).total_seconds()+18
        samples = np.array([r["coarse_time"]+r["fine_time"] for r in packets])-clock_origin
        indices = np.array([r["pri_count"] for r in packets])
        check_lattice(centers,samples,indices)
        power=np.load(source/f"power_{group}.npy",mmap_mode="r",allow_pickle=False)
        if power.shape[:2]!=(85,64):
            raise ValueError("Only registered original 64-pulse power cubes are permitted")
        initial=xmls[visit["parts"][0]["suffix"]]
        cfg=geo(packets,initial,initial.parent/"manifest.safe")
        ins=official/(cfg["instrument_model"]+"_instrument.xml")
        swath,=[e for e in ET.parse(ins).iter("swathParams") if e.findtext("swath")=="IW3"]
        speed=float(swath.findtext("radarParams/azimuthSteeringRate"))
        rate=2*cfg["carrier_hz"]/C*np.median(np.linalg.norm(orbit(centers[2:-2],1),axis=1))*np.deg2rad(speed)
        centers_model,metrics=anchor_centers(power[2:-2],centers[2:-2],1/pri,rate)
        if centers_model is None:
            raise ValueError("Could not reproduce already-admitted official steering fit")
        for old,cur in zip(prior_lock["groups"][str(group)]["anchored"],metrics,strict=True):
            for key in ("coherent_fraction","residual_p90_hz","intercept_alias_hz"):
                if not np.isclose(old[key],cur[key],rtol=0.,atol=1.e-8):
                    raise ValueError("The previously frozen optical-independent steering center changed")
        sub=INDICES-2
        freq_refs=centers_model[:,sub]
        spectrum=power[2:83:4]
        nominal=shape(mapping[group]["geometry"])
        zone=nominal.intersection(ocean)
        parts=[]
        counts={}
        for pi,item in enumerate(sorted(visit["parts"],key=lambda x:x["suffix"])):
            key=item["suffix"]
            annotation=xmls[key]
            config=geo(packets,annotation,annotation.parent/"manifest.safe")
            coords,points,_,_=centres(annotation,nominal,zone,12,intensity_reader=lambda _,y,x:np.ones((len(y),len(x))))
            with np.load(official/str(group)/f"sea_{key}.npz",allow_pickle=False) as z:
                mask,raw,stored_xy=z["mask"],z["power"],z["xy"]
            if coords.shape!=mask.shape or not coords[mask].all():
                raise ValueError("Projected wet cells changed from the original")
            xy=np.full((*mask.shape,2),np.nan)
            xy[mask]=stored_xy
            observed,valid,part=split_power(points[:,mask[coords]],spectrum,centers[INDICES],config,
                                             orbit,freq_refs,pri,clocks[group],raw[mask])
            core=ndimage.binary_erosion(mask,structure=np.ones((3,3))) & (ring_sum(mask.astype("i4"))>=100)
            if core.sum()!=item["searched_cells"]:
                raise ValueError("Historically locked search core changed")
            area,_=domain_geometry(xy,core)
            parts.append(area)
            core_total+=int(core.sum())
            images=[raw]
            for signal in observed:
                img=np.full(mask.shape,np.nan)
                img[mask]=signal
                images.append(img)
            physical=np.zeros(mask.shape,bool)
            physical[mask]=valid
            for name,safe,maps in (
                ("contrast",core & physical,scores_classic(images,mask,core,core & physical,ring_sum,score_grid)),
                ("sea_background",core & ndimage.binary_erosion(physical,structure=np.ones((3,3))),
                 scores_neural(images,core,core & ndimage.binary_erosion(physical,structure=np.ones((3,3))),nets,relative)),
            ):
                part[name+"_core_with_full_support"]=int(safe.sum())
                for ch,field in zip(CHANNELS,maps,strict=True):
                    arm=f"{name}_{ch}"
                    pos=core & (field==ndimage.maximum_filter(field,3,mode="constant",cval=-np.inf))
                    if name=="contrast":
                        pos &= field>0.
                    peaks[arm].extend((arm,float(field[r,c]),group,pi,int(r),int(c),*xy[r,c])
                                      for r,c in zip(*np.nonzero(pos)))
            counts[key]=part
        full=unary_union(parts)
        if abs(full.area/1.e6-visit["group_union_km2"])>=1.e-6:
            raise ValueError("Measured group area did not reproduce its prior lock")
        groups[group]=dict(steering_rate_hz_s=rate,clock=clocks[group],anchored=metrics,parts=counts,
                           exactly_reproduced_clock_windows=len(centers), contiguous_packet_count=len(indices),
                           maximum_center_spacing_change_vs_16pri_us=float(np.max(abs(np.diff(centers)-16*pri))*1.e6))
        domains[group]=full
        print("Completed radar-only group",group,"common grid size",int(sum(x["contrast_core_with_full_support"] for x in counts.values())),
              flush=True)
    total=unary_union(list(domains.values())).area/1.e6
    if core_total!=baseline["summed_searched_native_cells"] or abs(total-baseline["combined_exposure_km2"])>=1.e-6:
        raise ValueError("The original domain and denominator must reproduce")
    full={}
    summaries={}
    for arm,candidates in peaks.items():
        ordered=suppress(candidates)
        full[arm]=np.array([[z[2],z[-2],z[-1]] for z in ordered],dtype=float).reshape(-1,3)
        t=4. if arm.startswith("contrast") else cutoff
        summaries[arm]=dict(above_threshold=sum(q[1]>=t for q in ordered),
                            fixed_count={str(n):min(n,len(ordered)) for n in BUDGETS},
                            available_peaks=len(ordered))
    for name in ("contrast_all85","sea_background_all85"):
        older=prior_lock["report_counts"][name]
        if (summaries[name]["above_threshold"]!=older["threshold"]
                or summaries[name]["available_peaks"]!=older["all_peaks"]):
            raise ValueError("Existing all-85 baseline changed unexpectedly")
    lock=dict(protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
              comparison_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              previous_locked_comparison_sha256=sha256((PUBLIC/"october_tops_window_transfer/lock.json").read_bytes()).hexdigest(),
              raw_frame_starts_pulse_index=(16*INDICES).tolist(),pulses_per_frame=64,
              core_cells=core_total,area_km2=total,groups=groups, thresholds=dict(contrast=4.,sea_background=cutoff),
              original_model_ids_match_ordinary_source=model_ids, main_match_radius_m=200,
              frozen_positions_sha256=fingerprint(full), report_counts=summaries, references_opened=False,
              formal_confirmation_scored=False)
    save(work/"lock.json",lock)
    return domains,clocks,groups,orbit,config["carrier_hz"],full,summaries


def first_prefix(alerts, reference, radius, target, associate, max_found):
    if max_found < target:
        return None
    a,b=1,len(alerts)
    while a<b:
        mid=(a+b)//2
        if len(associate(alerts[:mid],reference,radius)[0])>=target:
            b=mid
        else:
            a=mid+1
    return a


def evaluate(project,data,work,domains,clocks,groups,orbit,carrier,arms,summary):
    from associate import associate
    from pyproj import Transformer
    sys.path.insert(0,str(PUBLIC/"october_motion_diagnostic"))
    from physical import slope,make_site
    from score import collect,read_instrument,references

    lock_bytes=(work/"lock.json").read_bytes()
    lock=json.loads(lock_bytes)
    assert not lock["references_opened"] and lock["frozen_positions_sha256"]==fingerprint(arms)
    inst=read_instrument(data/"october_focus_reference/private/matched_bursts.geojson",domains.keys())
    observed,crc,rows=collect(data/"independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip",[t for _,t in inst.values()])
    wgs=Transformer.from_crs(4326,3035,always_xy=True).transform
    ground,cohort=references(observed,inst,domains,wgs)
    old=read(project/"october_reference_scoring/results.json")
    if cohort!=old["cohort"] or crc!=old["day_archive_crc32"] or rows!=old["rows_streamed"]:
        raise ValueError("Independent historical reference changed")
    apparent={}
    for key,observations in ground.items():
        apparent[key]={}
        for group,xy in observations.items():
            moment=inst[group][1]
            velocity,_=slope(observed[key],moment)
            s=make_site(group,moment,xy,velocity[0],orbit,clocks[group],carrier)
            apparent[key][group]=s.project_delta(s.delta(s.en))
    small_ref = {"ground":ground, "apparent":apparent}
    desired = 12
    table={}
    for name,points in arms.items():
        windows={str(n):points[:n] for n in BUDGETS}
        windows["threshold"]=points[:summary[name]["above_threshold"]]
        windows["all_peaks"]=points
        table[name]={k:dict(alarms=len(part),matches={
            label:{str(radius):len(associate(part,labels,radius)[0]) for radius in RADII}
            for label,labels in small_ref.items()}) for k,part in windows.items()}
        whole=table[name]["all_peaks"]["matches"]["ground"]
        table[name]["first_prefix_twelve_ground"]={str(r):first_prefix(points,ground,r,desired,associate,whole[str(r)]) for r in RADII}
    earlier=read(PUBLIC/"october_tops_window_transfer/results.json")["working_points"]
    for name in ("contrast_all85","sea_background_all85"):
        if any(table[name][k]!=v for k,v in earlier[name].items()):
            raise ValueError("Existing all-85 threshold and reference counts did not reproduce")
    if (work/"lock.json").read_bytes()!=lock_bytes or fingerprint(arms)!=lock["frozen_positions_sha256"]:
        raise ValueError("Frozen arm ranking changed during association")
    save(work/"results.json",dict(ground_reference=len(ground),cohort=cohort,apparent_reference=len(apparent),
                                  working_points=table,crc32=crc,reference_rows=rows,
                                  lock_sha256=sha256(lock_bytes).hexdigest(),old_baselines_reproduced=True,
                                  formal_confirmation_scored=False,whole_sea_precision=None,
                                  whole_sea_true_false_alarm_rate=None))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if not args.verify and any((HERE/name).exists() for name in OUTPUTS):
        raise FileExistsError("Fixed half-window experiment already exists")
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(args.project)
    os.environ["SAR_RD_DATA_ROOT"]=str(args.data)
    sys.path.insert(0,str(args.project/"denmark_rd_blind_search"))
    with TemporaryDirectory(prefix="october_split_receipts_",dir=args.data) as scratch:
        out=Path(scratch)
        locked=build(args.project,args.data,out)
        print("All split arms locked before opening historical AIS.",flush=True)
        evaluate(args.project,args.data,out,*locked)
        if args.verify:
            proof={}
            for name in OUTPUTS:
                old=(HERE/name).read_bytes()
                if old!=(out/name).read_bytes():
                    raise ValueError(f"Replay differs for {name}")
                proof[name]=sha256(old).hexdigest()
            save(HERE/"verification.json",dict(byte_exact=proof,formal_confirmation_scored=False))
        else:
            for name in OUTPUTS:
                (out/name).replace(HERE/name)


if __name__=="__main__":
    main()
