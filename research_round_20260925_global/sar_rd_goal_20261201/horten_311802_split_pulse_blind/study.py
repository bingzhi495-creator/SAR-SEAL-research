"""Replay fixed public wet cells with cross-validated native RD frequency support."""

from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"horten_311802_blind_water_rd"
S=runpy.run_path(str(OLD/"study.py"))
A=runpy.run_path(str(OLD/"association.py"))
B=S["B"]
N=32
OFFSETS=np.asarray(S["OFFSETS"])
CORES=N//2+OFFSETS-1
CONTROLS=[0,*S["DRAW"]]
DOPPLER=np.asarray(B["DOPPLER_CONTROLS"])
CONTIGUOUS=(np.arange(16),np.arange(16,32))
INTERLEAVED=(np.arange(0,N,2),np.arange(1,N,2))
SHIFT=3
NAMES=("cross_half","within_half_control","shifted_frequency_control","interleaved_control")


def transform(timed, ids):
    window=np.hanning(len(ids))
    samples=np.zeros_like(timed)
    samples[:,ids,:]=timed[:,ids,:]*window[None,:,None]
    return np.fft.fftshift(np.fft.fft(samples,axis=1,norm="ortho"),axes=1)


def summaries(spectrum):
    power=np.mean(abs(spectrum)**2,axis=2)
    bands=np.lib.stride_tricks.sliding_window_view(power,3,axis=1).mean(axis=2)
    centre=bands[0,CORES]
    around=bands[1:,CORES]
    side=bands[0,CORES[None,:]+DOPPLER[:,None]]
    if min(centre.min(),around.min(),side.min())<=0:
        raise ValueError("Nonpositive power in one or more measured score windows")
    best_control=np.maximum(around.max(axis=0),side.max(axis=0))
    return 10*np.log10(centre/best_control),10*np.log10(centre/np.median(around,axis=0))


def held(folds, same_fold=False, shift=0):
    best=[int(np.argmax(relative)) for _,relative in folds]
    pairs=[]
    for select, j in enumerate(best):
        index=(j+shift)%len(OFFSETS)
        target=select if same_fold else 1-select
        pairs.append([values[index] for values in folds[target]])
    return tuple(float(value) for value in np.min(pairs,axis=0))


def score(samples, ranges, trace):
    tt=trace[:,None]+S["LOCAL"][None,:]
    frames=np.array([B["interpolate_track"](samples,tt+q) for q in CONTROLS])
    relative_range=ranges-ranges[N//2]
    phased=frames*np.exp(4j*np.pi*relative_range/S["C"].TX_WAVELENGTH_M)[None,:,None]
    folds=[summaries(transform(phased,ids)) for ids in CONTIGUOUS]
    crossed=[summaries(transform(phased,ids)) for ids in INTERLEAVED]
    return dict(zip(NAMES,[held(folds),held(folds,same_fold=True),held(folds,shift=SHIFT),held(crossed)],strict=True))


def self_check():
    B["verify_sign_and_periodicity"]()
    rng=np.random.default_rng(716)
    folds=[tuple(rng.normal(size=len(OFFSETS)) for _ in range(2)) for _ in range(2)]
    for shift in (0,SHIFT):
        assert held(folds,shift=shift)==held(list(reversed(folds)),shift=shift)
    peaks=np.arange(len(OFFSETS),dtype=float)
    identical=[(peaks,peaks),(peaks,peaks)]
    assert held(identical)==(12.,12.) and held(identical,shift=SHIFT)==(2.,2.)
    synthetic=np.exp(2j*np.pi*5*np.arange(N)/N)[None,:,None]
    for indexes in CONTIGUOUS:
        assert np.argmax(abs(transform(synthetic,indexes)[0,:,0]))==N//2+5


def verify_old(again):
    locked_bytes=(OLD/"results.json").read_bytes()
    locked=json.loads(locked_bytes)
    compared=deepcopy(again)
    variable=0
    for observed, expected in zip(compared["geometry"]["data"]["cmr"],locked["geometry"]["data"]["cmr"],strict=True):
        if observed["sha256"]!=expected["sha256"]:
            variable+=1
            observed["sha256"]=expected["sha256"]
    if compared!=locked:
        raise ValueError("Independent complete baseline comparison changed before AIS read")
    return sha256(locked_bytes).hexdigest(),variable


def build_sets(cells, base, halves, locked):
    prepared={}
    for origin, arms in base.items():
        seen={}
        for arm, full in arms.items():
            shapes={"full_32":full} | {name:values for name, values in halves[origin][arm].items()}
            target=locked["blind_candidates"][origin]["six_controls"][arm+"_after_nms"]
            checks={}
            for method, values in shapes.items():
                pairs=list(zip(cells,values,strict=True))
                strict=S["suppress"]([(cell, x) for cell,(x,y) in pairs if x>0 and y>=8])
                loose=S["suppress"]([(cell, x) for cell,(x,y) in pairs if x>0])
                ranked=S["suppress"]([(cell,x) for cell,(x,y) in pairs])
                checks[method]={"same_loose_burden":ranked[:target],"top_9":ranked[:9],"top_13":ranked[:13],
                                "fixed_six":loose,"fixed_six_with_8db":strict}
            if len(checks["full_32"]["fixed_six"])!=target:
                raise ValueError("Full baseline counts did not reproduce")
            seen[arm]=checks
        prepared[origin]=seen
    return prepared


def known_targets(grid, clock):
    refs=[]
    def capture(resolve):
        east,north=A["D"].transform(*resolve(clock))
        if any(max(abs(east-row.easting_m),abs(north-row.northing_m))<=100 for row in grid):
            refs.append((east,north))
    metadata=S["P"]["REFERENCES"]["apply_to_311802"](capture)
    return refs,metadata


def diagnostic(sets, refs):
    result={}
    for origin, arms in sets.items():
        result[origin]={}
        for time, methods in arms.items():
            result[origin][time]={method:{policy:A["match"](candidates,refs)
                                           for policy,candidates in thresholds.items()}
                                  for method,thresholds in methods.items()}
    return result


def run():
    self_check()
    halves={key:{arm:{method:[] for method in NAMES} for arm in ("tail","main")}
            for key in ("pdu","ipf_equivalent")}
    outcome=[]
    def collect(origin, arm, cell, compressed, trace, ranges):
        for method,value in score(compressed,ranges,trace).items():
            halves[origin][arm][method].append(value)

    def finish(prior,cells,baseline):
        baseline_sha,changed=verify_old(prior)
        planned=build_sets(cells,baseline,halves,prior)
        stable={o:{arm:{m:{k:len(v) for k,v in cut.items()} for m,cut in methods.items()}
                   for arm,methods in arms.items()} for o,arms in planned.items()}
        # Pinned candidates and their order are fixed before requesting any reference position.
        keys={o:{arm:{m:{k:[row.grid_id for row in v] for k,v in cut.items()} for m,cut in methods.items()}
                 for arm,methods in arms.items()} for o,arms in planned.items()}
        lock=sha256(json.dumps(keys,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        print(json.dumps({"fixed_candidate_order_sha256":lock,"blind_baseline_sha256":baseline_sha}),flush=True)
        beam,_,_=S["M"]["verified_receipts"]()
        left,right=map(datetime.fromisoformat,beam["packet_clock"]["packet_group_bounds_utc"])
        clock=left+(right-left)/2
        refs,evidence=known_targets(cells,clock)
        outcome.append({"baseline_blind_receipt_sha256":baseline_sha,"dynamic_http_response_hash_differences":changed,
                        "candidate_order_commitment_sha256":lock,"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                        "wet_grid_count":len(cells),"wet_grid_intersection_km2":prior["wet_cell_grid_area_km2"],
                        "actual_raw_science":prior["science"],"native_known_references":evidence["unique_references"],
                        "supported_known_references":len(refs),"blind_counts_before_positive_read":stable,
                        "association_clock_utc":clock.isoformat(),"by_origin_aperture_score_and_policy":diagnostic(planned,refs),
                        "formal_independently_scored_km2":0,"vessel_or_candidate_positions_written":0})
    S["run"](candidate_consumer=finish,sample_consumer=collect)
    result,=outcome
    return result


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"results.json")
    args=parser.parse_args()
    report=run()
    body=(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    args.output.write_bytes(body)
    print(sha256(body).hexdigest())
