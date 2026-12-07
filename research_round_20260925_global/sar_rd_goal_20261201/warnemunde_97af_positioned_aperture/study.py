"""Compare pre-registered geographical apertures on the same public Warnemünde echo."""
from argparse import ArgumentParser
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from scipy.interpolate import CubicHermiteSpline

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
NATIVE=runpy.run_path(str(ROOT/"warnemunde_97af_native_echo"/"study.py"))
FOCUS_DIR=ROOT/"warnemunde_97af_311771_focused_geometry"
sys.path.insert(0,str(FOCUS_DIR))
import native_gate as focus
sys.path.pop(0)
READOUT=runpy.run_path(str(ROOT/"horten_moss_311802_native_reference_contrast"/"study.py"))
N=32
WINDOWS={"north_outer_harbor":630,"civil_port_reference":566,"south_channel":503,"centre":688}
PROTOCOL_SHA="31ba1900c713fdb84d58c5ad10d3aa7c38f732d37a3926ecf8e11f39f52c2ef3"
NATIVE_SHA="a82a83e4270362443b0cb5a22d6664668351370bbc4f17d142433f0999218ae0"
GEOMETRY_SHA="29228c454bc1b3adca5c70e32ee3eb9b1447f072b2eb1c2586838242d3e24215"
CAP=5*1024**2
POL=("vh","vv")
EPOCH=NATIVE["EPOCH"]
QUALIFIED_KEYS=("counter","instrument_clock_ticks","native_datatake","rank","swst_code",
                "pri_code","decimation","quads","rd_geometry_bytes","cal_sweep_sas")


def pinned(path,expected):
    x=path.read_bytes()
    if sha256(x).hexdigest()!=expected:
        raise ValueError("Published fixed evidence changed")
    return json.loads(x)


def original_inputs():
    if sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError("Pre-science comparison changed")
    previous=pinned(ROOT/"warnemunde_97af_native_echo"/"results.json",NATIVE_SHA)
    gate=pinned(FOCUS_DIR/"native_gate_final.json",GEOMETRY_SHA)
    for label, chosen in WINDOWS.items():
        if label=="centre":
            if chosen!=previous["physical_receive_window"]["relative_fixed_first_pri"]:
                raise ValueError("Old centre read changed")
        else:
            left,right=gate["fixed_public_civil_anchor_support"][label]["robust_lobe"]["3"]["longest_run_echo_offsets_inclusive"]
            if chosen!=(left+right+1)//2-N//2:
                raise ValueError("Window must be the fixed centre of the measured geometry segment")
    return previous,gate


def make_preflight(previous):
    with ThreadPoolExecutor(2) as pool:
        channels=dict(zip(POL,pool.map(NATIVE["annotation_slice"],POL),strict=True))
    first=datetime.fromisoformat(previous["physical_receive_window"]["actual_utc_bounds"][0])
    last=datetime.fromisoformat(previous["physical_receive_window"]["actual_utc_bounds"][1])
    start=NATIVE["utc_microsecond"](first)
    choices={}
    for label, center in WINDOWS.items():
        ranges={}
        windows={}
        for pol,data in channels.items():
            _,part=data
            marks=part["clocks"]
            at=bisect_left(marks,start)
            count=previous["physical_receive_window"]["complete_iw1_pulse_count"]
            if marks[at]!=start or marks[at+count-1]!=NATIVE["utc_microsecond"](last):
                raise ValueError("Full echo cannot be pinned on the local annotation clock")
            windows[pol]=marks[at+center:at+center+N]
            ranges[pol]=NATIVE["exact_range"](data,windows[pol])
        if len(windows["vh"])!=N or windows["vh"]!=windows["vv"]:
            raise ValueError("Cross-polarization annotation support is unequal")
        choices[label]={"first_pri":center,"annotation_utc_microseconds":windows["vh"],
                        "scientific_ranges":ranges}
    total=sum(sum(arm["scientific_ranges"][p]["sizes"]) for arm in choices.values() for p in POL)
    if total>CAP:
        raise ValueError("Byte plan exceeds the pre-registered science cap")
    return {"protocol_sha256":PROTOCOL_SHA,"pinned_original_read":NATIVE_SHA,
            "pinned_antenna_plan":GEOMETRY_SHA,"planned_science_bytes":total,"apertures":choices,
            "metadata_bytes":sum(v[0]["text_and_index_transport_bytes"] for v in channels.values())}


def read_waveforms(preflight):
    jobs=[(label,pol,v["scientific_ranges"][pol],v["annotation_utc_microseconds"])
          for label,v in preflight["apertures"].items() for pol in POL]
    def retrieve(job):
        label,pol,plan,times=job
        return (label,pol),NATIVE["acquire"](pol,plan,times)
    with ThreadPoolExecutor(6) as pool:
        return dict(pool.map(retrieve,jobs))


def decoded_iq_and_clock(raw,times,pol,prior):
    from sentinel1decoder import _headers, _sentinel1decoder, constants as C
    from sentinel1decoder.utilities import range_dec_to_sample_rate

    headers=[]
    packets=[]
    pos=0
    while pos<len(raw):
        end=pos+7+int.from_bytes(raw[pos+4:pos+6],"big")
        headers.append(_headers.decode_secondary_header(raw[pos+6:pos+68]))
        packets.append(raw[pos+68:end])
        pos=end
    if pos!=len(raw) or len(packets)!=N:
        raise ValueError("Incomplete native aperture packet span")
    def one(field):
        value,={x[field] for x in headers}
        return value
    expected={"vh":1,"vv":0}[pol]
    if (one(C.RX_CHAN_ID_FIELD_NAME),one(C.SWATH_NUM_FIELD_NAME),one(C.BAQ_MODE_FIELD_NAME))!=(expected,10,12):
        raise ValueError("Wrong science receiver or mode")
    q=one(C.NUM_QUADS_FIELD_NAME)
    int_params={"rank":one(C.RANK_FIELD_NAME),"pri_s":one(C.PRI_FIELD_NAME),"swst_s":one(C.SWST_FIELD_NAME)}
    fs=range_dec_to_sample_rate(one(C.RANGE_DEC_FIELD_NAME))
    width=round(one(C.TX_PULSE_LEN_FIELD_NAME)*fs)
    if any(prior[k]!=v for k,v in int_params.items()) or width!=prior["chirp_samples"] or fs!=prior["sample_rate_hz"]:
        raise ValueError("Aperture does not share the published range/PRI geometry")
    t=np.arange(width)/fs
    chirp=np.exp(2j*np.pi*(one(C.TX_PULSE_START_FREQ_FIELD_NAME)*t+.5*one(C.TX_RAMP_RATE_FIELD_NAME)*t*t))/np.sqrt(width)
    iq=np.asarray(_sentinel1decoder.decode_batched_fdbaq_packets(packets,q))
    sample=np.asarray([_sentinel1decoder.decode_single_fdbaq_packet(x,q) for x in packets])
    if not np.array_equal(sample,iq) or iq.shape!=tuple(prior["full_raw_iq_shape"]):
        raise ValueError("Actual batch and per-packet decoding disagree")
    rc,err=NATIVE["matched_filter"](iq,chirp)
    if not np.isfinite(rc).all() or err>2e-12:
        raise ValueError("Actual direct matched filter verification failed")
    middle=focus.S.seconds(EPOCH+timedelta(microseconds=times[N//2]))
    offset=(np.arange(N)-N//2)*int_params["pri_s"]
    tx=middle+offset-(int_params["rank"]*int_params["pri_s"]+int_params["swst_s"])
    return rc,tx,float(err)


def two_way(xyz, tx, orbit, c):
    outward=np.linalg.norm(xyz-orbit(tx),axis=1)
    elapsed=2*outward/c
    for _ in range(4):
        elapsed=(outward+np.linalg.norm(xyz-orbit(tx+elapsed),axis=1))/c
    return elapsed*c/2


def power_summary(iq,col,distance,wavelength):
    col=col[:,None]+READOUT["FOOTPRINT"]
    p=[]
    for delta in (0,*READOUT["RANGE_CONTROLS"]):
        samples=READOUT["interpolate_track"](iq,col+delta)
        a=READOUT["remove_geometry_phase"](samples,distance,wavelength)
        p.append(np.mean(abs(a)**2,axis=1))
    bands=np.lib.stride_tricks.sliding_window_view(np.asarray(p),3,axis=1).mean(axis=2)
    centres=15+np.arange(-6,7)
    center=bands[0,centres]
    neighbors=bands[1:,centres]
    doppler=bands[0,np.vstack((centres-4,centres+4))]
    gap=10*np.log10(center/np.maximum(neighbors.max(axis=0),doppler.max(axis=0)))
    offset=int(np.argmax(gap))
    median=float(10*np.log10(center[offset]/np.median(neighbors[:,offset])))
    return float(gap[offset]),median,float(center.mean()),offset-6


def audit(preflight,previous,gate):
    raw=read_waveforms(preflight)
    for pol in POL:
        got=raw["centre",pol][2]
        for key in ("sha256","bytes","inclusive_archive_read_bounds"):
            if got[key]!=previous["sources"][pol][key]:
                raise ValueError("Old neutral echo does not match the real published bytes")
    comp={}
    for label,arm in preflight["apertures"].items():
        w=raw[label,"vh"][1]
        v=raw[label,"vv"][1]
        if any(any(a[k]!=b[k] for k in QUALIFIED_KEYS) for a,b in zip(w,v,strict=True)):
            raise ValueError("Original channels mismatch in physical timing or geometry")
        for p in POL:
            comp[label,p]=decoded_iq_and_clock(raw[label,p][0],arm["annotation_utc_microseconds"],p,previous["decoded"][p])
    focused=json.loads((FOCUS_DIR/"results.json").read_bytes())["exact_focused_and_parent"]
    xml=focus.focused_vectors_from_exact_xml(focused)
    vectors=focus.S.GEO["orbit_vectors"](xml)
    orbit=CubicHermiteSpline([focus.S.seconds(v[0]) for v in vectors],[v[2] for v in vectors],
                              [v[3] for v in vectors],axis=0,extrapolate=False)
    wave=focus.S.C/focused["radar"]["carrier_hz"]
    findings={}
    for label,point in focus.S.ANCHORS.items():
        xyz=np.array(focus.S.ECEF.transform(*point,0.))
        findings[label]={}
        for origin,first in gate["pdu_and_production_range_origins_m"].items():
            findings[label][origin]={}
            for pol in POL:
                per_arm={}
                for win in WINDOWS:
                    iq,tx,_=comp[win,pol]
                    r=two_way(xyz,tx,orbit,focus.S.C)
                    col=(r-first)/previous["decoded"][pol]["native_range_spacing_m"]
                    per_arm[win]=power_summary(iq,col,r,wave)
                center=per_arm["centre"][2]
                result={k:{"six_control_margin_db":a,"same_frequency_side_median_db":b,
                           "centre_mean_power_change_from_neutral_db":float(10*np.log10(energy/center)),
                           "chosen_residual_doppler_bin":f,"fixed_8db_pass":bool(a>0 and b>=8)}
                        for k,(a,b,energy,f) in per_arm.items()}
                main,neutral=result[label],result["centre"]
                findings[label][origin][pol]={"windows":result,
                      "own_minus_neutral_margin_db":main["six_control_margin_db"]-neutral["six_control_margin_db"],
                      "own_minus_neutral_side_median_db":main["same_frequency_side_median_db"]-neutral["same_frequency_side_median_db"]}
    return {"protocol_sha256":PROTOCOL_SHA,"science_bytes":sum(x[2]["bytes"] for x in raw.values()),
            "paired_physical_pri":len(WINDOWS)*N,
            "range_compression_residual_max":max(x[2] for x in comp.values()),
            "receipts":{label:{p:raw[label,p][2] for p in POL} for label in WINDOWS},
            "range_origins_m":gate["pdu_and_production_range_origins_m"],"registered_anchors_and_controls":findings,
            "formal_independently_scoreable_water_km2":0,"vessel_labels_read":0}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--preflight",required=True,type=Path)
    parser.add_argument("--plan-only",action="store_true")
    args=parser.parse_args()
    previous,gate=original_inputs()
    if args.preflight.exists():
        manifest=json.loads(args.preflight.read_bytes())
        if (manifest["protocol_sha256"],manifest["pinned_original_read"],manifest["pinned_antenna_plan"])!=(PROTOCOL_SHA,NATIVE_SHA,GEOMETRY_SHA):
            raise ValueError("Unrecognized fixed-window preflight")
        if ({k:v["first_pri"] for k,v in manifest["apertures"].items()}!=WINDOWS
                or sum(sum(a["scientific_ranges"][p]["sizes"]) for a in manifest["apertures"].values() for p in POL)>CAP):
            raise ValueError("Preflight does not reproduce the declared waveform intervals or budget")
    else:
        manifest=make_preflight(previous)
        NATIVE["write_json"](args.preflight,manifest)
    print("Exact same-pulse dual-pol allocation",manifest["planned_science_bytes"],flush=True)
    if not args.plan_only:
        results=audit(manifest,previous,gate)
        NATIVE["write_json"](args.output,results)
