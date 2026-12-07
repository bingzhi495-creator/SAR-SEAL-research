"""Lock exact 194F/140336 pair from public annotation, headers, and independent geometry."""
import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"horten_dec07_194f_native_admission"
sys.path.insert(0,str(SOURCE))
import study as admission
import geometry as base_geometry
sys.path.remove(str(SOURCE))

G = admission.G
N = admission.N
BURST = 140336
SIZE = 32
PROTOCOL_SHA = "09ecb29a3cddb398fdb3b6df24b6be48bc84b3a10db9bb58891a54215b29102f"


def check_protocol():
    if sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError("Pre-science protocol bytes differ")


def load_common():
    with ThreadPoolExecutor(max_workers=4) as pool:
        raw_job = pool.submit(admission.read_raw_metadata)
        focus_job = pool.submit(admission.read_focused)
        cat_job = pool.submit(admission.catalogues)
        beam_job = pool.submit(base_geometry.auxiliary_names)
        root,chart,focus = focus_job.result()
        coverage,catalogue,_ = cat_job.result()
        return raw_job.result(),root,chart,focus,coverage,catalogue,beam_job.result()


def prepare_sweep(raw, from_focused, to_cdse, beam):
    span = admission.SPAN
    epoch = span["EPOCH_ANNOTATION"]
    clocks,sizes,offsets = (raw[k] for k in ("clocks","sizes","offsets"))
    guess = bisect_left(clocks,span["microseconds"](from_focused-epoch))
    estimate_last = guess + beam["expected_echo_pulses"] - 1
    ids = sorted(set(range(guess-4,guess+5))|set(range(estimate_last-5,estimate_last+9)))
    def exact_header(i):
        archive = N["Archive"](raw["archive"].url,cap=72)
        body = archive.get(raw["base"]+offsets[i],68)
        header = G["unpack_header"](body)
        if header["size"]!=sizes[i]:
            raise ValueError("Header measured length differs from annotation")
        return header
    with ThreadPoolExecutor(max_workers=8) as pool:
        heads = dict(zip(ids,pool.map(exact_header,ids),strict=True))
    echo = lambda i:(heads[i]["swath"],heads[i]["signal"]) == (12,0)
    first, = [i for i in ids if i-1 in heads and echo(i) and not echo(i-1)]
    last, = [i for i in ids if i+1 in heads and i>first+1 and echo(i) and not echo(i+1)]
    count = last-first+1
    maps = {tuple(heads[i][k] for k in ("rank","pri_code","swst_code","decimation","quads")) for i in (first,last)}
    (rank,pri,swst,dec,quads), = maps
    if (dec!=9 or count!=beam["expected_echo_pulses"]
        or heads[last]["counter"]-heads[first]["counter"]!=count-1 or any(raw["missing"][first:last+1])):
        raise ValueError("Original headers, timings or missing flags disagree with the whole echo sweep")
    time = [epoch+timedelta(microseconds=t) for t in clocks[first:last+1]]
    dt = pri/G["F_REF"]
    if (time[0]<from_focused-timedelta(microseconds=20) or time[-1]>to_cdse
        or max(abs((v-time[0]).total_seconds()-i*dt) for i,v in enumerate(time))>20e-6):
        raise ValueError("Absolute sensing clock and header PRI continuity disagree")
    return time,first,{"raw_boundary_echo_pri_counters":[heads[first]["counter"],heads[last]["counter"]],
                       "actual_echo_window_utc":[dt.isoformat() for dt in (time[0],time[-1])],
                       "actual_echo_count":count,"header_probe_bytes":len(ids)*68,
                       "l0_annotation_sha256":raw["annot_sha256"],
                       "input_native_quadratures":quads,
                       "expected_native_rank":rank,"native_pri_s":dt,"native_swst_code":swst,
                       "expected_native_decimation":dec}


def geometry_masks(root, beam, orbit, clocks, sweep, resolve):
    rel_time = G["seconds"]
    receive = np.array([rel_time(t) for t in clocks])
    rank_pri = sweep["expected_native_rank"]*sweep["native_pri_s"]
    commanded = rank_pri+sweep["native_swst_code"]/G["F_REF"]
    suppress = G["SUPPRESSION"]
    replica = float(root.findtext(".//referenceReplica/timeDelay"))
    c = G["C"]
    origins = {"pdu_suppression":(commanded+suppress)*c/2,
               "production_sensitivity":(commanded+suppress-replica-beam["bias_s"])*c/2}
    settings = root.find("./generalAnnotation/productInformation")
    rate = float(settings.findtext("azimuthSteeringRate"))
    if abs(rate-beam["rate"])>1e-8 or abs(float(root.findtext(".//downlinkValues/pri"))-sweep["native_pri_s"])>1e-8:
        raise ValueError("Focused settings and actual packet PRI/beam disagree")
    wavelength = c/float(settings.findtext("radarFrequency"))
    fs = 1.25*G["F_REF"]
    spacing = c/(2*fs)
    out_count = 2*sweep["input_native_quadratures"]-round(fs*float(root.findtext(".//downlinkValues/txPulseLength")))+1
    steering = rate*(receive-(receive[0]+receive[-1])/2)
    nearest = min(root.findall(".//dcEstimate"),
                  key=lambda q:abs((admission.UTC(q.findtext("fineDceAzimuthStartTime"))-clocks[0]).total_seconds()))
    poly = np.fromstring(nearest.findtext("geometryDcPolynomial"),sep=" ")
    dc_origin = float(nearest.findtext("t0"))
    gps = np.asarray([resolve(t) for t in clocks])
    by_lobe = {key:np.ones(len(clocks),dtype=bool) for key in beam["lobe_bounds_deg"]}
    distance_ok = np.ones(len(clocks),dtype=bool)
    for h in base_geometry.H:
        xyz = np.column_stack(G["TRANSFORM"].transform(gps[:,0],gps[:,1],np.full(len(gps),h)))
        for t_tx in (receive-commanded,receive-rank_pri):
            line = xyz-orbit(t_tx)
            outward = np.linalg.norm(line,axis=1)
            travel = 2*outward/c
            for _ in range(4):
                travel = (outward+np.linalg.norm(xyz-orbit(t_tx+travel),axis=1))/c
            for origin in origins.values():
                distance = c*travel/2-origin
                distance_ok &= (distance>=base_geometry.RANGE_MARGIN)&(distance<=(out_count-1)*spacing-base_geometry.RANGE_MARGIN)
            vel = orbit(t_tx,1)
            speed = np.linalg.norm(vel,axis=1)
            look = np.rad2deg(np.arcsin(np.einsum("ij,ij->i",vel,line)/(speed*outward)))
            yaw = np.rad2deg(np.arcsin(-np.polynomial.polynomial.polyval(travel-dc_origin,poly)*wavelength/(2*speed)))
            relative = look-steering-yaw
            for name,(lo,hi) in beam["lobe_bounds_deg"].items():
                by_lobe[name] &= (relative>=lo+base_geometry.AXIS_UNCERTAINTY)&(relative<=hi-base_geometry.AXIS_UNCERTAINTY)
    return {name:mask&distance_ok for name,mask in by_lobe.items()} | {"range":distance_ok},origins,out_count


def frozen_pair():
    check_protocol()
    raw,root,charts,focus,coverage,catalogue,beam = load_common()
    original = (SOURCE/"results.json").read_bytes()
    pinned = json.loads(original)
    if (sha256(original).hexdigest()!=base_geometry.BASE_SHA
        or focus["actual_vh_xml_sha256"]!=pinned["focused"]["actual_vh_xml_sha256"]):
        raise ValueError("Ordinary radar admission no longer matches")
    clocks,first,sweep = prepare_sweep(raw,charts[BURST]["sensing_first"],admission.UTC(catalogue[BURST]["End"]),beam)
    orbit = base_geometry.build_orbit(root,G["EPOCH"])
    masks_by_ref = []
    def inspect(key,resolve):
        if key == BURST:
            masks_by_ref.append(geometry_masks(root,beam,orbit,clocks,sweep,resolve))
    reference = admission.actual_independent(coverage,catalogue,charts,inspect)
    if reference["unique_positive_references_across_both_bursts"]!=1 or len(masks_by_ref)!=1:
        raise ValueError("Exactly one prior civil reference expected")
    masks,origins,out_count = masks_by_ref[0]
    bounds = np.flatnonzero(np.diff(np.r_[False,masks["3"],False]))
    lens = bounds[1::2]-bounds[::2]
    longest = int(np.max(lens,initial=0))
    tail = len(clocks)-SIZE
    valid = False
    arms = {}
    if longest>=SIZE:
        index = int(np.argmax(lens))
        center = int(bounds[2*index]+(longest-SIZE)//2)
        off = slice(tail,tail+SIZE)
        valid = bool(center+SIZE<=tail and masks["range"][off].all() and not masks["3"][off].any() and not masks["6"][off].any())
        for arm,begin in (("main",center),("tail",tail)):
            subset = slice(begin,begin+SIZE)
            arms[arm] = {"echo_offsets_inclusive":[begin,begin+SIZE-1],
                         "clock_bounds_utc":[clocks[i].isoformat() for i in (begin,begin+SIZE-1)],
                         "supported_pulses":{k:int(v[subset].sum()) for k,v in masks.items()}}
    return {"aquisition":"194F / 140336 / IW3 / VH","protocol_sha256":PROTOCOL_SHA,
            "zero_new_complex_radar_bytes":0,"geometry_based_windows":arms,
            "eligible_for_equal_window_measurement":valid,"longest_joint_3db_run":longest,
            "sweep_support_counts":{k:int(v.sum()) for k,v in masks.items()},
            "predicted_range_compressed_column_count":out_count,
            "origins_m":origins,"sweep":sweep,"unique_independent_reference":1,
            "metadata_focus_sha256":focus["actual_vh_xml_sha256"],
            "actual_140336_dual_pol_ais_replay_count":reference["burst_evidence"][BURST]["unique_supported_references"],
            "formal_independently_scoreable_water_km2":0}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    opt = cli.parse_args()
    answer = frozen_pair()
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(answer,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps(answer,sort_keys=True),flush=True)

