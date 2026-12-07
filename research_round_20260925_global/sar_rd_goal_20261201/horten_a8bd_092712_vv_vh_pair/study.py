"""Verify exact, already registered A8BD two-window VV/VH pair availability."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HELPERS = runpy.run_path(str(ROOT/"horten_194f_vv_vh_synchronous"/"pair.py"))
NEXT_HASH = "8e7cb365bf2f74835ec53cc079bdddc235d48d6fe4a813fc6945e96fe5a826e6"
VH_HASH = "c317f914b2f1b9df6d8897b4481b46b9ada7d4946934f162dc7af423bca7411f"
PROTOCOL_HASH = "b30aa7141cff86380147b2d362c8f63bc905604489f66e3c1b352418686a09a1"
EPOCH = HELPERS["EPOCH"]
SPAN = HELPERS["SPAN"]
N = 32
VV_CAP = 1_200_000
ALL_CAP = 2_200_000
PAIR_FIELDS=("instrument_clock_ticks","counter","native_datatake","swath","signal","rank",
             "pri_code","swst_code","decimation","quads","rd_geometry_bytes","cal_sweep_sas")


def exact_json(path,digest):
    content=path.read_bytes()
    if sha256(content).hexdigest()!=digest:
        raise ValueError(f"Unexpected ordinary receipt digest for {path.name}")
    return json.loads(content)


def inputs():
    protocol=(HERE/"PROTOCOL_ZH.md").read_bytes()
    if sha256(protocol).hexdigest()!=PROTOCOL_HASH:
        raise ValueError("Public pre-science protocol changed.")
    geom=exact_json(ROOT/"horten_a8bd_092712_geometry"/"results.json",NEXT_HASH)
    retr=exact_json(ROOT/"horten_a8bd_092712_native_fixed_recheck"/"results.json",VH_HASH)
    g=geom["geometry"]
    if retr["geometry_receipt_sha256"]!=NEXT_HASH or g["references"]["unique_references"]!=2:
        raise ValueError("Prior A8BD physical scene or recorded independent cohort changed")
    windows = {"registered_main_lobe":{"clock_bounds_utc":g["geometry_only_next_32_window"]["clock_utc"],
                                       "echo_offsets_inclusive":[682,713]},
               "old_tail":{"clock_bounds_utc":geom["native"]["exact_existing_32_utc"],
                           "echo_offsets_inclusive":[1298,1329]}}
    for arm,value in windows.items():
        if retr["read"][arm]["physical_echo_offsets"]!=value["echo_offsets_inclusive"]:
            raise ValueError("Verified physical PRI offsets differ from declared protocol.")
    return geom,retr,windows


def plan(provenance,windows,old):
    read,all_delta={},{}
    for arm,value in windows.items():
        t0,t1=[SPAN["microseconds"](datetime.fromisoformat(x)-EPOCH) for x in value["clock_bounds_utc"]]
        indices={}
        for pol in ("vv","vh"):
            package=provenance[pol]
            block=package["bounded_annotation"][arm]
            at=HELPERS["nearest_start"](block["clocks"],t0,20)
            if at is None or at+N>=len(block["offsets"]):
                raise ValueError(f"{arm} / {pol} full clock support missing.")
            stop=at+N
            clock=block["clocks"][at:stop]
            if pol=="vh" and (clock[0],clock[-1])!=(t0,t1):
                raise ValueError("VH clocks differ from existing public receipt.")
            if any(block["missing"][at:stop]):
                raise ValueError(f"Missing frames in {arm} {pol}.")
            start=package["base"]+block["offsets"][at]
            length=block["offsets"][stop]-block["offsets"][at]
            if length!=sum(block["sizes"][at:stop]):
                raise ValueError(f"Declared pulse lengths disagree with offset for {arm} {pol}.")
            if pol=="vh":
                from_receipt="bytes "+str(start)+"-"+str(start+length-1)+"/"
                if not old["read"][arm]["content_range"].startswith(from_receipt):
                    raise ValueError("VH preflight byte support differs from previous public receipt.")
            indices[pol]=clock
            read[arm,pol]=(start,length,block["sizes"][at:stop])
        a=np.asarray(indices["vv"])-np.asarray(indices["vh"])
        all_delta[arm]=[int(x) for x in a]
        if max(abs(a))>20:
            raise ValueError(f"Clock proximity gate failed; retain missing data for {arm}.")
    budget={pol:sum(v[1] for (_,k),v in read.items() if pol==k) for pol in ("vv","vh")}
    if sum(budget.values())>ALL_CAP or budget["vv"]>VV_CAP:
        raise ValueError("The two registered windows exceed their pre-science byte budget")
    return read, all_delta, budget


def measure(entry,url):
    key,(start,count,sizes)=entry
    archive=HELPERS["StrictArchive"](url,cap=count+4)
    pieces=[]
    for offset in range(start,start+count,64_000):
        pieces.append(archive.get(offset,min(64_000,start+count-offset)))
    raw=b"".join(pieces)
    headers=[]
    for offset,length in zip(accumulate(sizes,initial=0),sizes):
        line=HELPERS["row_header"](raw[offset:offset+68])
        if (line["swath"],line["signal"],line["error"],line["size"])!=(12,0,0,length):
            raise ValueError("Fixed public scientific interval has a wrong packet or corruption.")
        headers.append(line)
    if any(b["counter"]-a["counter"]!=1 for a,b in zip(headers[:-1],headers[1:],strict=True)):
        raise ValueError("Fixed public echo span has noncontiguous transmit PRI.")
    return key, (raw,headers,{"content_range":f"bytes {start}-{start+count-1}/{archive.known_bytes}",
                             "bytes":len(raw),"sha256":sha256(raw).hexdigest()})


def validate_decode(raw):
    import importlib.metadata
    from sentinel1decoder import _headers, _sentinel1decoder, constants
    from sentinel1decoder.utilities import range_dec_to_sample_rate

    version=importlib.metadata.version("sentinel1decoder")
    if version!="1.1.1":
        raise ValueError("Decode requires the previous verified sentinel1decoder 1.1.1.")
    pos=0
    rows,payload=[],[]
    while pos<len(raw):
        length=int.from_bytes(raw[pos+4:pos+6],"big")+7
        rows.append(_headers.decode_secondary_header(raw[pos+6:pos+68]))
        payload.append(raw[pos+68:pos+length])
        pos+=length
    if pos!=len(raw) or len(rows)!=N:
        raise ValueError("Actual science packet span could not be decoded exactly.")
    def one(field):
        items={row[field] for row in rows}
        value,=items
        return value
    quadratures=one(constants.NUM_QUADS_FIELD_NAME)
    fs=range_dec_to_sample_rate(one(constants.RANGE_DEC_FIELD_NAME))
    chirp_size=round(one(constants.TX_PULSE_LEN_FIELD_NAME)*fs)
    t=np.arange(chirp_size)/fs
    f=one(constants.TX_PULSE_START_FREQ_FIELD_NAME)
    k=one(constants.TX_RAMP_RATE_FIELD_NAME)
    iq=np.asarray(_sentinel1decoder.decode_batched_fdbaq_packets(payload,quadratures),dtype=np.complex128)
    controls=np.asarray([_sentinel1decoder.decode_single_fdbaq_packet(p,quadratures) for p in payload])
    if iq.shape!=(32,2*quadratures) or not np.array_equal(iq,controls) or not np.isfinite(iq).all():
        raise ValueError("Batch and packetwise FDBAQ decoding disagree or are nonfinite.")
    ref=np.exp(2j*np.pi*(f*t+.5*k*t*t))/np.sqrt(chirp_size)
    compressed=fftconvolve(iq,ref.conj()[None,::-1],mode="valid",axes=1)
    cond=np.isfinite(compressed).all()
    if not cond:
        raise ValueError("Compressed native IQ contains a nonfinite value.")
    residual=max(abs(compressed[a,b]-np.vdot(ref,iq[a,b:b+chirp_size]))
                 for a,b in ((0,100),(15,compressed.shape[1]//2),(31,compressed.shape[1]-101)))
    residual=float(residual/np.max(abs(compressed)))
    if residual>2e-12:
        raise ValueError("Direct range-compression check failed.")
    return {"decoder_version":version,"bitwise_batch_packet_match":True,"all_samples_finite":True,
            "raw_iq_shape":list(iq.shape),"range_compressed_shape":list(compressed.shape),
            "native_sampling_hz":fs,"chirp_samples":chirp_size,"fdbaq":one(constants.BAQ_MODE_FIELD_NAME),
            "distance_compression_direct_error_relative":residual}


def run(decode, preflight=None, consumer=None):
    geom,old,windows=inputs()
    source=old["source_public_archive"]
    maps={pol:HELPERS["package"](pol,source,windows) for pol in ("vh","vv")}
    reads,deltas,budget=plan(maps,windows,old)
    print("Exact public science byte preflight",budget,flush=True)
    if preflight is not None:
        expected={f"{arm}:{pol}":{"offset":first,"size":count,"packet_count":len(sizes)}
                  for (arm,pol),(first,count,sizes) in reads.items()}
        checked={"source":source,"science_budget_exact":budget,"archive_intervals_preflight":expected,
                 "observed_annotation_delta_us_min_max":{k:[min(v),max(v)] for k,v in deltas.items()},
                 "protocol_sha256":PROTOCOL_HASH,"scientific_payloads_not_used_to_compute_this_receipt":True}
        with preflight.open("x",encoding="utf-8") as f:
            f.write(json.dumps(checked,sort_keys=True,indent=2,allow_nan=False)+"\n")
    with ThreadPoolExecutor(4) as workers:
        measured=dict(workers.map(lambda entry:measure(entry,source),reads.items()))
    paired={}
    for arm,w in windows.items():
        v,h=(measured[arm,pol] for pol in ("vv","vh"))
        locked=old["read"][arm]
        if h[2]!={k:locked[k] for k in h[2]}:
            raise ValueError("Read A8BD VH bytes differ from existing public digest.")
        pairs=list(zip(v[1],h[1],strict=True))
        mismatch={field:sum(a[field]!=b[field] for a,b in pairs) for field in PAIR_FIELDS}
        valid=sum(all(a[field]==b[field] for field in PAIR_FIELDS) and (a["rx"],b["rx"])==(0,1) for a,b in pairs)
        paired[arm]={"exact_synchronous_pairs":valid,"pair_field_mismatches":mismatch,
                     "annotation_vv_minus_vh_extrema_us":[min(deltas[arm]),max(deltas[arm])],
                     "vv_receiver_code":sorted({p["rx"] for p in v[1]}),"vh_receiver_code":sorted({p["rx"] for p in h[1]}),
                     "receiver_gain_code_mismatches":sum(a["receiver_gain_code"]!=b["receiver_gain_code"] for a,b in pairs),
                     "public_science_ranges":{"vv":v[2],"vh":h[2]},"fixed_physical_window":w}
        if decode and valid==N:
            paired[arm]["range_compression_check"]={pol:validate_decode(measured[arm,pol][0]) for pol in ("vv","vh")}
    counts={pol:{k:x[k] for k in ("index_sha256","text_and_index_transport_bytes","member_bytes")}
            | {"public_annotation_partial_metadata":{arm:{k:z[k] for k in ("annotation_sha256","annotation_bytes","verified_index_boundary_anchors")}
                        for arm,z in x["bounded_annotation"].items()}} for pol,x in maps.items()}
    result = {"source":source,"acquisition":"A8BD / 092712 / IW3","matched_packet_audit":paired,
            "complete_same_pulse_pairs":sum(x["exact_synchronous_pairs"] for x in paired.values()),
            "unique_archived_science_packets":len(windows)*2*N,"public_science_bytes_by_polarization":budget,
            "public_indexed_metadata":counts,"previous_public_geometry_receipt_sha256":NEXT_HASH,
            "previous_public_vh_receipt_sha256":VH_HASH,"protocol_sha256":PROTOCOL_HASH,
            "previously_recorded_independent_references":2,"new_AIS_labels_or_vessel_locations_read":0,
            "formal_independent_scoring_area_km2":0,"decoded_in_current_trial":decode}
    if consumer is not None:
        frames = {}
        for (arm, pol), (raw, _, _) in measured.items():
            block = maps[pol]["bounded_annotation"][arm]
            utc = datetime.fromisoformat(windows[arm]["clock_bounds_utc"][0])
            index = HELPERS["nearest_start"](block["clocks"], SPAN["microseconds"](utc-EPOCH), 20)
            times = [EPOCH+timedelta(microseconds=int(x)) for x in block["clocks"][index:index+N]]
            frames[arm, pol] = raw, times
        consumer(result, frames, geom)
    return result


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--decode",action="store_true")
    cli.add_argument("--preflight",type=Path)
    opt=cli.parse_args()
    result=run(opt.decode,opt.preflight)
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"complete_same_pulse_pairs":result["complete_same_pulse_pairs"],
                      "bytes":result["public_science_bytes_by_polarization"]}),flush=True)

