"""Read only the two registered 140336 VH science ranges and test an existing positive reference."""
import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

from window_lock import admission, base_geometry, G, N, BURST, SIZE, check_protocol


HERE = Path(__file__).resolve().parent
PREDECESSOR = HERE.parent/"horten_a8bd_092712_native_fixed_recheck"/"study.py"
W = runpy.run_path(str(PREDECESSOR))
METHOD = W["METHOD"]
C = W["C"]
MAX_SCIENCE = 1_000_000


def read_both(raw, locked):
    span = admission.SPAN
    epoch = span["EPOCH_ANNOTATION"]
    first = datetime.fromisoformat(locked["sweep"]["actual_echo_window_utc"][0])
    index = bisect_left(raw["clocks"],span["microseconds"](first-epoch))
    offsets = raw["offsets"]
    starts,pieces = {},{}
    clock = lambda i:epoch+admission.timedelta(microseconds=raw["clocks"][i])
    if clock(index)!=first or raw["annot_sha256"]!=locked["sweep"]["l0_annotation_sha256"]:
        raise ValueError("Original measurement annotation differs from locked timing")
    total = 0
    for arm,portion in locked["geometry_based_windows"].items():
        pre,post = portion["echo_offsets_inclusive"]
        pos,stop = index+pre,index+post+1
        if pre<0 or post>=locked["sweep"]["actual_echo_count"] or stop-pos!=SIZE or any(raw["missing"][pos:stop]):
            raise ValueError("Fixed complete same-sweep window is not supported by the raw index")
        t = [clock(i) for i in range(pos,stop)]
        if [t[i].isoformat() for i in (0,-1)]!=portion["clock_bounds_utc"]:
            raise ValueError("Exact window clocks no longer match the pre-science lock")
        count = offsets[stop]-offsets[pos]
        total += count
        starts[arm] = (pos,count,t)
    if total>MAX_SCIENCE or starts["main"][0]+SIZE>starts["tail"][0]:
        raise ValueError("The two non-overlapping ranges fail the predeclared cap")
    reader = N["Archive"](raw["archive"].url,cap=MAX_SCIENCE+4)
    proof = {}
    for arm,(pos,count,t) in starts.items():
        body = reader.get(raw["base"]+offsets[pos],count)
        pieces[arm] = (body,t)
        proof[arm] = reader.reads[-1]
    return pieces,proof


def measure(decoded, root, charts, coverage, catalogue, locked):
    orbit = base_geometry.build_orbit(root,G["EPOCH"])
    carrier = float(root.findtext(".//radarFrequency"))
    nominal = C.SPEED_OF_LIGHT_MPS/C.TX_WAVELENGTH_M
    if abs(carrier-nominal)>1e6:
        raise ValueError("Measured A8BD-comparison phase method expects a Sentinel-1 carrier")
    functions = W["FunctionType"],W["SimpleNamespace"]
    old = METHOD["compare"]
    compare = functions[0](old.__code__,old.__globals__|{"C":functions[1](TX_WAVELENGTH_M=C.SPEED_OF_LIGHT_MPS/carrier)},
                           name=old.__name__)
    seen = []
    def score(key,resolve):
        if key!=BURST:
            return
        arms = {}
        for arm,(iq,t,tx,fields) in decoded.items():
            pos = np.array([resolve(clock) for clock in t])
            xyz = np.column_stack(G["TRANSFORM"].transform(pos[:,0],pos[:,1],np.zeros(len(pos))))
            distance = W["P"]["two_way"](xyz,tx,orbit)
            if not np.isfinite(distance).all():
                raise ValueError("Non-finite same-time independent reference projection")
            spacing = fields["range_spacing_m"]
            arms[arm] = {name:compare(iq,(distance-origin)/spacing,distance)
                         for name,origin in locked["origins_m"].items()}
        seen.append(arms)
    ref = admission.actual_independent(coverage,catalogue,charts,score)
    if len(seen)!=1 or ref["unique_positive_references_across_both_bursts"]!=1:
        raise ValueError("Independent reference cohort differs from the registered single positive")
    (arms,) = seen
    out = {}
    for name in locked["origins_m"]:
        old,new = arms["tail"][name],arms["main"][name]
        def summarize(row):
            return {"power_ratio_vs_same_doppler_controls_db":row[0],"power_ratio_vs_same_range_controls_db":row[1],
                    "exceeded_all_six":row[2]}
        out[name] = {"tail":summarize(old),"main":summarize(new),
                     "paired_main_minus_tail_same_doppler_controls_db":new[0]-old[0],
                     "paired_main_minus_tail_same_range_controls_db":new[1]-old[1]}
    return out,carrier


def run():
    check_protocol()
    METHOD["verify_sign_and_periodicity"]()
    blob = (HERE/"window_lock.json").read_bytes()
    registered = json.loads(blob)
    if not registered["eligible_for_equal_window_measurement"]:
        raise ValueError("Predeclared geometry fails; no science bytes attempted")
    with ThreadPoolExecutor(max_workers=3) as pool:
        raw_job = pool.submit(admission.read_raw_metadata)
        focus_job = pool.submit(admission.read_focused)
        cat_job = pool.submit(admission.catalogues)
        root,charts,focus = focus_job.result()
        coverage,catalogue,_ = cat_job.result()
        raw = raw_job.result()
    if focus["actual_vh_xml_sha256"]!=registered["metadata_focus_sha256"]:
        raise ValueError("Exact production orbit from locked same-chain SLC differs")
    raw_windows,read = read_both(raw,registered)
    print("Actual public VH bytes:",{k:v["bytes"] for k,v in read.items()},flush=True)
    sw = registered["sweep"]
    geometry_bridge = {"native":{"range_header":{"rank":sw["expected_native_rank"],"quads":sw["input_native_quadratures"],
                         "decimation":sw["expected_native_decimation"],"pri_code":round(sw["native_pri_s"]*G["F_REF"]),
                         "swst_code":sw["native_swst_code"]}},
                       "geometry":{"chirp_samples":2*sw["input_native_quadratures"]-
                                   registered["predicted_range_compressed_column_count"]+1}}
    decoded = {name:W["decode"](*wave,geometry_bridge) for name,wave in raw_windows.items()}
    if len({fields["instrument_datatake_header_code"] for _,_,_,fields in decoded.values()})!=1:
        raise ValueError("The two original VH ranges do not belong to the same take")
    outcomes,carrier = measure(decoded,root,charts,coverage,catalogue,registered)
    return {"acquisition":registered["aquisition"],"protocol_sha256":registered["protocol_sha256"],
            "pre_science_geometry_window_lock_sha256":sha256(blob).hexdigest(),
            "original_archive":raw["archive"].url,"raw_original_pulses":2*SIZE,"raw_new_science_bytes":sum(v["bytes"] for v in read.values()),
            "waveform_receipts":read,"packet_and_numerical_checks":{key:v[3] for key,v in decoded.items()},
            "carrier_hz":carrier,"origins_m":registered["origins_m"],
            "paired_local_outcomes":outcomes,"distinct_independent_reference":1,
            "new_focused_pixel_bytes":0,"formal_independently_scoreable_water_km2":0}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    opt = cli.parse_args()
    answer = run()
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(answer,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps(answer["paired_local_outcomes"],sort_keys=True),flush=True)

