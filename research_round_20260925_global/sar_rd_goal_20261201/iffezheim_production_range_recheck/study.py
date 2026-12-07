"""Replay fixed raw windows after actual same-product instrument range-origin calibration."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.signal import fftconvolve
import zstandard

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent / "iffezheim_targeted_native_windows"
CONTINUITY = runpy.run_path(str(TARGET / "study.py"))
PARENT = HERE.parent / "iffezheim_rhine_closed_reach_native"
GEOMETRY = HERE.parent / "iffezheim_lock_geolocation"
EXPECTED_PROTOCOL = "965ce98f9f87bc54244d162116794b5b4ad8a905b3b8d41fedbdf0c80a3c8e19"
ORIGINS = {"40DA":95.5227534323,"79BF":95.5206548851}
REFERENCES = {"40DA":"3D7D","79BF":"EF86"}


def payload(path):
    return json.loads(path.read_bytes())


def measure(key, old, parent, geo):
    reader = CONTINUITY["LimitedReader"]()
    header = CONTINUITY["read_verified_meta"](parent["header"], reader, size=210_000)
    packets = CONTINUITY["TERMS"]["headers_from_prefix"](header)
    first = packets[0]
    desc = json.loads(CONTINUITY["read_verified_meta"](parent["array_metadata"], reader))
    rows, chunk = desc["chunk_grid"]["configuration"]["chunk_shape"]
    tx_count = old["chirp_samples"]
    fs = old["range_sample_rate_hz"]
    pieces = []
    for item in old["echo"]:
        raw,status = reader.read(item["source"])
        if sha256(raw).hexdigest() != item["sha256"] or status != item["status"] or len(raw) != item["bytes"]:
            raise ValueError("Earlier scientific echo checksum changed")
        body = zstandard.ZstdDecompressor().decompress(raw,max_output_size=rows*chunk*8)
        arr = np.frombuffer(body,dtype="<c8").reshape(rows,chunk)
        pieces.append(arr[:32])
    lo, hi = old["raw_support"]
    first_block = int(old["echo"][0]["source"].rsplit("/",1)[-1])*chunk
    x = np.hstack(pieces)[:,lo-first_block:hi-first_block+1].astype(np.complex128)
    if x.shape != (32,512+tx_count-1) or np.count_nonzero(x) != old["real_input_nonzero"]:
        raise ValueError("Earlier original sample shape and count failed")
    t = np.arange(tx_count)/fs
    chirp = np.exp(2j*np.pi*(first["tx_pulse_start_freq"]*t+.5*first["tx_ramp_rate"]*t**2))/np.sqrt(tx_count)
    rc = fftconvolve(x,chirp[::-1].conj()[None,:],axes=1,mode="valid")
    rd = np.fft.fftshift(np.fft.fft(rc*np.hanning(32)[:,None],axis=0,norm="ortho"),axes=0)
    absolute = np.arange(old["new_distance_output"][0],old["new_distance_output"][1]+1)
    gr = old["range_sample_spacing_m"]
    shift = ORIGINS[key]/gr
    revised = {}
    new_masks, old_masks = {}, {}
    for name, entry in geo["estimates"].items():
        before = entry["nominal_chamber_columns"]
        after = [v-shift for v in before]
        new_masks[name] = (absolute>=np.floor(after[0])) & (absolute<=np.ceil(after[1]))
        old_masks[name] = (absolute>=np.floor(before[0])) & (absolute<=np.ceil(before[1]))
        revised[name] = entry | {"calibrated_chamber_columns":after}
    recheck = CONTINUITY["summarize"](rd,first["pri"],old_masks,geo["estimates"])
    if recheck["measurements"] != old["measurements"]:
        raise ValueError("Original contrast arms failed exact replay")
    result = CONTINUITY["summarize"](rd,first["pri"],new_masks,revised)
    changes = {
        name: {arm: z["contrast_db_both_flanks"]-old["measurements"][name][arm]["contrast_db_both_flanks"]
               for arm,z in controls.items()}
        for name,controls in result["measurements"].items()
    }
    return result | {"origin_correction_m":ORIGINS[key], "production_l1_reference":REFERENCES[key],
                     "distance_column_decrease":shift,"corrected_distance_envelope":
                     {name:z["calibrated_chamber_columns"] for name,z in revised.items()},
                     "nominal_baseline_comparison_db":changes,"read_total_bytes":reader.total,
                     "exact_original_measurements_reproduced":True}


def run():
    if sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest() != EXPECTED_PROTOCOL:
        raise ValueError("Protocol hash changed")
    production_file = HERE.parent/"iffezheim_exact_production"/"receipt.json"
    production = payload(production_file)["production"]
    if any(production[k]["GRD"] != REFERENCES[k] or abs(production[k]["range_origin_increase_m"] - ORIGINS[k]) > 1e-8
           for k in ORIGINS):
        raise ValueError("Fixed same-parent production offsets do not match the real receipt")
    geographical = payload(GEOMETRY/"geometry.json")["radar"]
    parent = payload(PARENT/"native_echo.json")
    old = payload(TARGET/"receipt.json")
    with ThreadPoolExecutor(2) as pool:
        jobs = {key:pool.submit(measure,key,old["radar"][key],parent[key],geographical[key])
                for key in ORIGINS}
        result = {key:job.result() for key,job in jobs.items()}
    return {"protocol_sha256":EXPECTED_PROTOCOL, "radar":result,"formal_scored_water_km2":0,
            "training_updates":0, "confirmed_vessel_occupancy":0,"raw_files_written":0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    r = run()
    args.output.write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+"\n",
                           encoding="utf8",newline="\n")
    print(json.dumps({k:v["exact_original_measurements_reproduced"] for k,v in r["radar"].items()}),flush=True)
