"""Replay A8BD's two locked VH windows and compare the matched references in memory."""
from argparse import ArgumentParser
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType, SimpleNamespace

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GEOMETRY = ROOT / "horten_a8bd_092712_geometry"
G = runpy.run_path(str(GEOMETRY / "study.py"))
METHOD = runpy.run_path(str(ROOT / "horten_moss_311802_native_reference_contrast" / "study.py"))
P = METHOD["P"]
C = P["C"]
DECODER = P["NATIVE"]
SIZE = 32
SCIENCE_LIMIT = 1_000_000
GEOMETRY_SHA = "8e7cb365bf2f74835ec53cc079bdddc235d48d6fe4a813fc6945e96fe5a826e6"
PROTOCOL_PREDECESSOR_SHA = "3e5c0c37fbc05f8425941c2db198548e6e50caab487e5b887562cb6fafcf514b"
CLOCK_TOLERANCE = 2**-16 + 1e-6


def receipt():
    raw = (GEOMETRY/"results.json").read_bytes()
    protocol = (GEOMETRY/"PROTOCOL_ZH.md").read_bytes()
    if sha256(raw).hexdigest() != GEOMETRY_SHA or sha256(protocol).hexdigest() != PROTOCOL_PREDECESSOR_SHA:
        raise ValueError("The exact registered geometry or protocol does not match")
    return json.loads(raw)


def read_windows(raw, registered):
    plan = registered["geometry"]["geometry_only_next_32_window"]
    fixed = raw["fixed"]
    first = datetime.fromisoformat(registered["native"]["actual_echo_endpoints_utc"][0])
    spans = G["SPAN"]
    first_index = bisect_left(raw["clocks"],spans["microseconds"](first-spans["EPOCH_ANNOTATION"]))
    if raw["utc"](first_index) != first:
        raise ValueError("The original annotation lost the registered physical IW3 start")
    new = first_index + plan["offset_from_actual_first_echo_zero_based"]
    if new+SIZE-1 != first_index + plan["last_offset_inclusive"]:
        raise ValueError("The shared support window is not 32 packets")
    indices = {"registered_main_lobe":new, "old_tail":raw["start"]}
    endpoints = {key:[raw["utc"](i),raw["utc"](i+SIZE-1)] for key,i in indices.items()}
    if endpoints["registered_main_lobe"] != list(map(datetime.fromisoformat,plan["clock_utc"])):
        raise ValueError("Actual annotation UTC differs from the frozen shared support window")
    if endpoints["old_tail"] != list(map(datetime.fromisoformat,fixed["science_utc_bound"])):
        raise ValueError("Actual annotation UTC differs from the historic tail")
    offsets = raw["offsets"]
    base = raw["base"]
    bytes_to_read = sum(offsets[i+SIZE]-offsets[i] for i in indices.values())
    if bytes_to_read > SCIENCE_LIMIT or abs(indices["old_tail"]-new) < SIZE:
        raise ValueError("Exact union failed the byte cap or the disjointness check")
    if any(raw["missing"][j] for i in indices.values() for j in range(i,i+SIZE)):
        raise ValueError("One of the fixed distinct packets is marked missing")
    # Keep the raw_annotation cap strict and use a separate capped reader for the science only.
    archive = G["NATIVE"]["Archive"](fixed["url"],cap=SCIENCE_LIMIT+4)
    blobs = {}
    proofs = {}
    for name,i in indices.items():
        offset = offsets[i]
        count = offsets[i+SIZE]-offset
        body = archive.get(base+offset,count)
        proof = archive.reads[-1]
        if name == "old_tail" and proof["sha256"] != fixed["science_sha256"]:
            raise ValueError("The tail bytes changed from the public historic receipt")
        if name == "old_tail" and list((base+offset,base+offset+count-1)) != fixed["science_outer_range"]:
            raise ValueError("The historic tail byte interval differs")
        blobs[name] = (body,[raw["utc"](j) for j in range(i,i+SIZE)])
        proofs[name] = proof | {"physical_echo_offsets":[i-first_index,i-first_index+SIZE-1]}
    return blobs,proofs


def decode(payload, annotations, geom):
    rows, data = DECODER["envelopes"](payload)
    inv = lambda name:DECODER["invariant"](rows,name)
    swath,signal,mode,rx,error = map(inv,(C.SWATH_NUM_FIELD_NAME,C.SIGNAL_TYPE_FIELD_NAME,
                                        C.BAQ_MODE_FIELD_NAME,C.RX_CHAN_ID_FIELD_NAME,C.ERROR_FLAG_FIELD_NAME))
    if (swath,signal,mode,rx,error) != (12,0,12,1,0):
        raise ValueError(f"Unexpected swath, signal, FDBAQ mode, VH receiver or error: {(swath,signal,mode,rx,error)}")
    pri_count = [row[C.PRI_COUNT_FIELD_NAME] for row in rows]
    if not np.all(np.diff(pri_count) == 1):
        raise ValueError("Noncontiguous actual PRI header counts")
    clock = [DECODER["GPS_EPOCH"] + timedelta(seconds=row[C.COARSE_TIME_FIELD_NAME]-18+row[C.FINE_TIME_FIELD_NAME])
             for row in rows]
    annotation_error = max(abs((a-b).total_seconds()) for a,b in zip(clock,annotations,strict=True))
    if annotation_error > 20e-6:
        raise ValueError("Actual raw packet time differs from the annotated UTC")
    pri,rank,swst,q,dec = map(inv,(C.PRI_FIELD_NAME,C.RANK_FIELD_NAME,C.SWST_FIELD_NAME,
                                 C.NUM_QUADS_FIELD_NAME,C.RANGE_DEC_FIELD_NAME))
    nominal = geom["native"]["range_header"]
    if (rank,q,dec) != (nominal["rank"],nominal["quads"],nominal["decimation"]):
        raise ValueError("Waveform raw parameter differs from the earlier geometry")
    if abs(pri-nominal["pri_code"]/G["F_REF"]) > 1e-12 or abs(swst-nominal["swst_code"]/G["F_REF"]) > 1e-12:
        raise ValueError("Packet clock parameter differs from the earlier geometry")
    fs = DECODER["range_dec_to_sample_rate"](dec)
    width = round(inv(C.TX_PULSE_LEN_FIELD_NAME)*fs)
    if width != geom["geometry"]["chirp_samples"]:
        raise ValueError("The physical chirp length differs from earlier range support")
    time = np.arange(width)/fs
    freq,rate = inv(C.TX_PULSE_START_FREQ_FIELD_NAME),inv(C.TX_RAMP_RATE_FIELD_NAME)
    chirp = np.exp(2j*np.pi*(freq*time + .5*rate*time**2))/np.sqrt(width)
    library = DECODER["decoder"]
    iq = np.asarray(library.decode_batched_fdbaq_packets(data,q),dtype=np.complex128)
    singles = np.asarray([library.decode_single_fdbaq_packet(item,q) for item in data])
    if iq.shape != (SIZE,2*q) or not np.array_equal(iq,singles) or not np.isfinite(iq).all():
        raise ValueError("Batch and single-packet FDBAQ do not agree or are invalid")
    compressed = fftconvolve(iq,chirp[None,::-1].conj(),mode="valid",axes=1)
    direct_checks = ((0,100),(15,compressed.shape[1]//2),(31,compressed.shape[1]-101))
    rel_error = float(max(abs(compressed[i,j] - np.vdot(chirp,iq[i,j:j+width])) for i,j in direct_checks)
                      / abs(compressed).max())
    if not np.isfinite(compressed).all() or rel_error >= 2e-12:
        raise ValueError("Explicit range compression check failed")
    delta = (np.arange(SIZE)-SIZE//2)*pri
    center = clock[SIZE//2]
    refined = [center+timedelta(seconds=float(d)) for d in delta]
    uniform_error = max(abs((a-b).total_seconds()) for a,b in zip(refined,clock,strict=True))
    if uniform_error > CLOCK_TOLERANCE:
        raise ValueError("Timing reconstruction exceeds one actual fine clock tick")
    delay = rank*pri+swst
    transmit = G["seconds"](center)+delta-delay
    proof = {"header_bounds_utc":[clock[0].isoformat(),clock[-1].isoformat()],
             "raw_iq_shape":list(iq.shape),"range_compressed_shape":list(compressed.shape),
             "instrument_datatake_header_code":inv(C.DATA_TAKE_ID_FIELD_NAME),"swath":swath,
             "signal_type":signal,"fdbaq":mode,"rx_channel":rx,"pri_s":pri,
             "sample_rate_hz":fs,"range_spacing_m":C.SPEED_OF_LIGHT_MPS/(2*fs),
             "header_vs_annotation_max_s":annotation_error,"uniform_pri_vs_header_max_s":uniform_error,
             "max_direct_range_residual":rel_error,"batch_single_decoder_bit_equal":True}
    return compressed,refined,transmit,proof


def calculate(root, blobs, registered):
    vectors = G["GEO"]["orbit_vectors"](root)
    frame = {row[1] for row in vectors}
    if frame not in ({"Earth Fixed"},{"EARTH_FIXED"}):
        raise ValueError("Exact production orbit is not documented ECEF")
    orbit = CubicHermiteSpline([G["seconds"](v[0]) for v in vectors],[v[2] for v in vectors],
                              [v[3] for v in vectors],axis=0,extrapolate=False)
    # Rebind only the measured carrier while retaining the existing phase and six-controls code.
    carrier = float(root.findtext(".//radarFrequency"))
    nominal = C.SPEED_OF_LIGHT_MPS/C.TX_WAVELENGTH_M
    if abs(carrier-nominal) > 1e6:
        raise ValueError("The production annotation carrier is outside the expected Sentinel-1 band")
    comparisons = METHOD["compare"]
    namespace = comparisons.__globals__ | {"C":SimpleNamespace(TX_WAVELENGTH_M=C.SPEED_OF_LIGHT_MPS/carrier)}
    compare = FunctionType(comparisons.__code__,namespace,name=comparisons.__name__)
    decoded = {name:decode(*bundle,registered) for name,bundle in blobs.items()}
    if len({window[3]["instrument_datatake_header_code"] for window in decoded.values()}) != 1:
        raise ValueError("The two packet windows belong to different instrument takes")
    paths = {name:[] for name in decoded}
    def consume(resolve):
        for name,(_,times,tx,_) in decoded.items():
            ll = np.asarray([resolve(t) for t in times])
            xyz = np.column_stack(G["TRANSFORM"].transform(ll[:,0],ll[:,1],np.zeros(len(ll))))
            radius = P["two_way"](xyz,tx,orbit)
            if not np.isfinite(radius).all():
                raise ValueError("Nonfinite orbit-projected distance")
            paths[name].append(radius)

    references = G["apply_references"](consume)
    origins = registered["geometry"]["range_origin_variants_m"]
    observations = {origin:{} for origin in origins}
    controls_scope = {}
    for arm,(compressed,_,_,proof) in decoded.items():
        rows = paths[arm]
        if len(rows) != 2:
            raise ValueError("Expected two spatial reference tracks")
        spacing = proof["range_spacing_m"]
        center_conflict = 0
        full_support_overlap = 0
        for i,j in ((0,1),(1,0)):
            separation = (rows[j]-rows[i])/spacing
            center_conflict += sum(bool(np.any(np.abs(separation-offset) <= 17)) for offset in METHOD["RANGE_CONTROLS"])
            full_support_overlap += sum(bool(np.any(np.abs(separation-offset) <= 33)) for offset in METHOD["RANGE_CONTROLS"])
        controls_scope[arm] = {"other_reference_center_in_range_control":center_conflict,
                               "other_reference_33column_neighborhood_overlaps_range_control":full_support_overlap}
        for label,origin in origins.items():
            observations[label][arm] = [compare(compressed,(distance-origin)/spacing,distance)
                                        for distance in rows]

    outcomes = {}
    for label,arms in observations.items():
        tail,main = map(np.asarray,(arms["old_tail"],arms["registered_main_lobe"]))
        by_window = {}
        for name,obs in (("old_tail",tail),("registered_main_lobe",main)):
            by_window[name] = {"all_six_controls_exceeded":int(obs[:,2].sum()),
                               "both_control_medians_exceeded":int(((obs[:,0]>0)&(obs[:,1]>0)).sum()),
                               "vs_same_doppler_min_median_max_db":P["describe"](obs[:,0]),
                               "vs_same_range_min_median_max_db":P["describe"](obs[:,1])}
        outcomes[label] = by_window | {
            "paired_main_minus_tail_vs_same_doppler_min_median_max_db":P["describe"](main[:,0]-tail[:,0]),
            "paired_main_minus_tail_vs_same_range_min_median_max_db":P["describe"](main[:,1]-tail[:,1]),
            "newly_exceed_all_six":int(((main[:,2]>0)&(tail[:,2]==0)).sum()),
            "no_longer_exceed_all_six":int(((main[:,2]==0)&(tail[:,2]>0)).sum())}
    return outcomes,references,controls_scope,{name:window[3] for name,window in decoded.items()},carrier


def run():
    METHOD["verify_sign_and_periodicity"]()
    registered = receipt()
    with ThreadPoolExecutor(max_workers=2) as workers:
        orbit_job = workers.submit(G["exact_focused"])
        raw_job = workers.submit(G["raw_annotation"])
        raw = raw_job.result()
        root,_,slc = orbit_job.result()
    if slc["focused_vh_annotation_sha256"] != registered["focused"]["focused_vh_annotation_sha256"]:
        raise ValueError("Focused geometry metadata changed from the public pre-registration")
    print("Reopened exact published geometry and original annotation.",flush=True)
    waves, reads = read_windows(raw,registered)
    print("Both exact public science ranges read:", {k:v["bytes"] for k,v in reads.items()},flush=True)
    results,references,scope,decoded,carrier = calculate(root,waves,registered)
    return {"acquisition":"A8BD / 092712 / IW3 / VH", "source_public_archive":raw["fixed"]["url"],
            "geometry_receipt_sha256":GEOMETRY_SHA,"previous_geometry_protocol_sha256":PROTOCOL_PREDECESSOR_SHA,
            "analysis_protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "stored_raw_footprint":"raw packet and geographic reference only in RAM",
            "raw_annotation_metadata_bytes":raw["archive"].transferred,
            "used_exact_focused_vh_geometry_metadata":slc["focused_vh_annotation_bytes"],
            "unique_science_bytes":sum(v["bytes"] for v in reads.values()),
            "new_science_bytes":reads["registered_main_lobe"]["bytes"],"scored_science_pulses":SIZE*2,
            "same_physical_pulses_per_window_used_for_both_references":True,
            "references":references,"decoded":decoded,"read":reads,
            "folded_doppler_bin_width_hz":1/(SIZE*decoded["old_tail"]["pri_s"]),
            "controls":scope,"origins_m":registered["geometry"]["range_origin_variants_m"],"focused_annotation_carrier_hz":carrier,
            "local_power_outcomes":results,"new_focused_pixels_bytes":0,
            "formal_independently_scoreable_water_km2":0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"results.json")
    args = parser.parse_args()
    result = run()
    with args.output.open("x",encoding="utf-8") as out:
        body = json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n"
        out.write(body)
    print(json.dumps(result["local_power_outcomes"],sort_keys=True))

