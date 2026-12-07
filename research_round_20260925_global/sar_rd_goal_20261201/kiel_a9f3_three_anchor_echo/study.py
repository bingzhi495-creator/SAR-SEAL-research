"""Fixed two-window A9F3 raw RD comparison at three public harbour anchors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from importlib.util import module_from_spec, spec_from_file_location
import sys

import numpy as np
from pyproj import Transformer
from scipy.interpolate import CubicHermiteSpline
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
N = 32
STARTS = {"neutral":688,"main":716}
FIRST,LAST = 688,747
CAP = 2_621_440
POL = ("vh","vv")


def read_pairs(ds, pair, native, previous):
    url = previous["official_raw_archive"]
    question = {"survey":{"clock_bounds_utc":[t.isoformat() for t in ds.WINDOW]}}
    with ThreadPoolExecutor(3) as pool:
        job = pool.submit(pair["StrictArchive"],url,100)
        meta = dict(zip(POL,pool.map(lambda p:pair["package"](p,url,question),POL),strict=True))
        host = job.result()
    first_stamp = native["utc_microsecond"](datetime.fromisoformat(previous["vh_verified_group"]["actual_utc_bounds"][0]))
    output = {}
    spans = {}
    for p,m in meta.items():
        loc = m["bounded_annotation"]["survey"]
        if (m["index_sha256"]!=previous["ancillary"][p]["index_sha256"]
                or loc["annotation_sha256"]!=previous["ancillary"][p]["annotation_sha256"]):
            raise ValueError("A9F3 science source differs from the witnessed header index")
        i = ds.nearest(loc["clocks"],first_stamp)+FIRST
        j = i+LAST-FIRST+1
        if any(loc["missing"][i:j]):
            raise ValueError("No annotated gaps permitted in either science channel")
        base = m["base"]
        spans[p] = (base+loc["offsets"][i],base+loc["offsets"][j])
        output[p] = (loc["sizes"][i:j],loc["clocks"][i:j])
    if sum(b-a for a,b in spans.values())>CAP:
        raise ValueError("Planned A9F3 science exceeds the preregistered ceiling")
    tasks = [(p,start,min(64_000,b-start)) for p,(a,b) in spans.items() for start in range(a,b,64_000)]
    pieces = {p:[] for p in POL}
    with ThreadPoolExecutor(8) as pool:
        for (p,_,_),data in zip(tasks,pool.map(lambda t:ds.exact_read(url,t[1],t[2],host.known_bytes),tasks),strict=True):
            pieces[p].append(data)
    blobs = {p:b"".join(values) for p,values in pieces.items()}
    packets = {}
    for p,b in blobs.items():
        sizes,_ = output[p]
        cuts = np.r_[0,np.cumsum(sizes)]
        if cuts[-1]!=len(b):
            raise ValueError("Annotation split disagrees with measured science interval")
        packets[p] = [b[a:z] for a,z in zip(cuts[:-1],cuts[1:],strict=True)]
    physical_first = previous["vh_verified_group"]["first_to_last_pri_counts"][0]
    for i,(h,v) in enumerate(zip(packets["vh"],packets["vv"],strict=True)):
        info = {p:pair["row_header"](r[:68]) for p,r in (("vh",h),("vv",v))}
        a,b = info["vh"],info["vv"]
        if ((a["rx"],b["rx"],a["swath"],a["signal"],a["error"],b["error"])!=(1,0,10,0,0,0)
                or any(a[k]!=b[k] for k in ds.CLOCK_FIELDS) or a["counter"]!=physical_first+FIRST+i):
            raise ValueError("A9F3 sampled science has an unpaired or damaged hardware PRI")
        for p,packet in (("vh",h),("vv",v)):
            t = native["EPOCH"]+timedelta(microseconds=output[p][1][i])
            if abs((native["source_clock"](packet[:68])-t).total_seconds())>20e-6 or info[p]["size"]!=len(packet):
                raise ValueError("Packet clock/size does not reproduce independently archived metadata")
    proof = {p:{"bytes":len(b),"sha256":sha256(b).hexdigest(),"absolute_range":[spans[p][0],spans[p][1]-1]}
             for p,b in blobs.items()}
    return packets,output["vh"][1],proof


def compress(packets):
    from sentinel1decoder import _headers,_sentinel1decoder,constants as C
    from sentinel1decoder.utilities import range_dec_to_sample_rate
    images, envelope = {}, {}
    for pol,raw in packets.items():
        header = [_headers.decode_secondary_header(p[6:68]) for p in raw]
        def stable(key):
            value, = {r[key] for r in header}
            return value
        count = stable(C.NUM_QUADS_FIELD_NAME)
        rate = range_dec_to_sample_rate(stable(C.RANGE_DEC_FIELD_NAME))
        length = round(rate*stable(C.TX_PULSE_LEN_FIELD_NAME))
        if stable(C.BAQ_MODE_FIELD_NAME) not in (12,13,14):
            raise ValueError("Expected Sentinel-1 FDBAQ")
        frames = [p[68:] for p in raw]
        iq = _sentinel1decoder.decode_batched_fdbaq_packets(frames,count).astype(np.complex128)
        if iq.shape!=(LAST-FIRST+1,2*count) or not all(np.array_equal(iq[k],
                _sentinel1decoder.decode_single_fdbaq_packet(frames[k],count)) for k in (0,31,59)):
            raise ValueError("Selected independent decode probes disagree")
        t = np.arange(length)/rate
        freq = stable(C.TX_PULSE_START_FREQ_FIELD_NAME)
        ramp = stable(C.TX_RAMP_RATE_FIELD_NAME)
        chirp = np.exp(2j*np.pi*(freq*t+.5*ramp*t**2))/np.sqrt(length)
        x = fftconvolve(iq,chirp[None,::-1].conj(),mode="valid",axes=1)
        if not np.isfinite(x).all():
            raise ValueError("Native compressed samples must be finite")
        images[pol] = x
        envelope[pol] = {"shape":list(x.shape),"sample_rate_hz":rate,"chirp_samples":length,"baq":stable(C.BAQ_MODE_FIELD_NAME),
                         "rank":stable(C.RANK_FIELD_NAME),"pri_s":stable(C.PRI_FIELD_NAME),"swst_s":stable(C.SWST_FIELD_NAME)}
    if envelope["vh"]!=envelope["vv"]:
        raise ValueError("Two channels have different native distance support")
    return images,envelope["vh"]


def compare(blind, ds, mpc, root, data, clocks, meta, physics):
    orbit_rows = mpc.GEO["orbit_vectors"](root)
    t0 = ds.START
    orbit = CubicHermiteSpline([(x[0]-t0).total_seconds() for x in orbit_rows],
                              [v[2] for v in orbit_rows],[v[3] for v in orbit_rows],axis=0)
    tra = Transformer.from_crs(4979,4978,always_xy=True)
    native = physics["coverage"]
    if (meta["shape"][1]!=native["range_compressed_columns_from_header_and_focused_pulse"]
            or abs(mpc.C/(2*meta["sample_rate_hz"])-native["range_sampling_spacing_m"])>1e-10):
        raise ValueError("Actual range compression disagrees with pre-science geometry")
    radius_origin = native["range_header_origins_m"]
    wavelength_hz = float(root.findtext(".//productInformation/radarFrequency"))
    output = {}
    for key,origin in radius_origin.items():
        arm_scores = {}
        for arm,start in STARTS.items():
            offset = start-FIRST
            ctr = (clocks[offset+N//2]-t0).total_seconds()
            tx = ctr+(np.arange(N)-N//2)*meta["pri_s"]-meta["rank"]*meta["pri_s"]-meta["swst_s"]
            results = {p:[] for p in POL}
            for lon,lat in ds.ANCHORS:
                xyz = np.array(tra.transform(lon,lat,0.0))
                out = np.linalg.norm(xyz-orbit(tx),axis=1)
                delay = 2*out/mpc.C
                for _ in range(4):
                    delay = (out+np.linalg.norm(xyz-orbit(tx+delay),axis=1))/mpc.C
                dist = delay*mpc.C/2
                cells = (dist-origin)/native["range_sampling_spacing_m"]
                for p in POL:
                    results[p].append(blind.frequency_scores(data[p][offset:offset+N],cells,dist,wavelength_hz))
            arm_scores[arm] = blind.reductions(results)
        output[key] = {}
        for mode,base in arm_scores["neutral"].items():
            main = arm_scores["main"][mode]
            output[key][mode] = {"central_fixed_gate_count":int(((base[:,0]>0)&(base[:,1]>=8)).sum()),
                                 "main_fixed_gate_count":int(((main[:,0]>0)&(main[:,1]>=8)).sum()),
                                 "six_control_margin_delta_db_by_anchor":list(main[:,0]-base[:,0]),
                                 "main_margin_db_by_anchor":list(main[:,0]),
                                 "central_margin_db_by_anchor":list(base[:,0])}
    return output


def main():
    ds = SimpleNamespace(**runpy.run_path(str(ROOT/"kiel_a9f3_physical_clock/study.py")))
    beam = runpy.run_path(str(ROOT/"kiel_a9f3_mainlobe_timing/study.py"))
    pair = runpy.run_path(str(ROOT/"horten_194f_vv_vh_synchronous/pair.py"))
    native = runpy.run_path(str(ROOT/"warnemunde_97af_native_echo/study.py"))
    mpc = SimpleNamespace(**runpy.run_path(str(ROOT/"horten_a8bd_092712_geometry/study.py")))
    loc = ROOT/"horten_194f_vv_vh_synchronous"
    spec = spec_from_file_location("a9f3_public_physical_baseline",loc/"blind.py")
    blind = module_from_spec(spec)
    sys.path.insert(0,str(loc))
    try:
        spec.loader.exec_module(blind)
    finally:
        sys.path.pop(0)
    r = json.loads((ds.HERE/"results.json").read_bytes())
    physics = json.loads((ROOT/"kiel_a9f3_mainlobe_timing/results.json").read_bytes())
    if physics["coverage"]["common_all_anchors"]["3"]["centre_32_indices_inclusive"]!=[716,747]:
        raise ValueError("Fixed aperture is not the verified robust common 32 PRI")
    with ThreadPoolExecutor(2) as pool:
        f = pool.submit(beam["original_vh"],ds,r["focused"],pair)
        g = pool.submit(read_pairs,ds,pair,native,r["native"])
        packets,times,receipt = g.result()
        print("Exact native packet transfer",json.dumps(receipt),flush=True)
        data,meta = compress(packets)
        root,metadata = f.result()
    clocks = [native["EPOCH"]+timedelta(microseconds=t) for t in times]
    counts = compare(blind,ds,mpc,root,data,clocks,meta,physics)
    return {"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),"measured_channels":receipt,
            "tested_fixed_anchor_count":len(ds.ANCHORS),"actual_compression":meta,"window_starts":STARTS,"counts":counts,
            "same_burst_focused_metadata_bytes":metadata,"vessel_labels_read":0,"formal_scoreable_km2":0}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    result = main()
    with p.parse_args().output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
