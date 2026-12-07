"""Read and verify a fixed small dual-polarization Sentinel-1D IW1 echo interval."""
from argparse import ArgumentParser
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import runpy

from requests import RequestException
from urllib3.exceptions import HTTPError as StreamError

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAIR = runpy.run_path(str(ROOT/"horten_194f_vv_vh_synchronous"/"pair.py"))
A = PAIR["StrictArchive"]
SPAN = PAIR["SPAN"]
EPOCH = PAIR["EPOCH"]
PROTOCOL_SHA = "e2aa2744d48867c20dc7f99eb53cecc54a68f70122860c292569410ca06aac4d"
URL = ("https://nbstds.met.no/thredds/fileServer/nbsArchive/S1D/2026/12/06/IW/"
       "S1D_IW_RAW__0SDV_20261206T165204_20261206T165236_005787_00B231_97AF.zip")
FOCUS_START = datetime.fromisoformat("2026-12-06T16:52:20.960373+00:00")
WINDOW_BOUNDS = (FOCUS_START - timedelta(seconds=.10), FOCUS_START + timedelta(seconds=1.20))
PROBE_COUNT = 40
SCIENCE_CAP = 2**21
META_CAP = 2**20
MIN_PACKETS = 1000
N = 32


def annotation_slice(pol):
    params={"survey":{"clock_bounds_utc":[v.isoformat() for v in WINDOW_BOUNDS]}}
    meta = PAIR["package"](pol,URL,params)
    part=meta["bounded_annotation"]["survey"]
    return meta,part


def utc_microsecond(t):
    return SPAN["microseconds"](t-EPOCH)


def source_clock(packet):
    gps = datetime.fromisoformat("1980-01-06T00:00:00+00:00")
    coarse=int.from_bytes(packet[6:10],"big")
    fine=int.from_bytes(packet[10:12],"big")
    return gps+timedelta(seconds=coarse-18+(fine+.5)*2**-16)


def eligible(headers):
    return (
        headers["swath"]==10 and headers["signal"]==0 and headers["error"]==0
        and headers["rx"]==1
    )


def plan(vh, archive):
    meta, part=vh
    times, offsets, sizes = (part[x] for x in ("clocks","offsets","sizes"))
    left,right=[bisect_left(times,utc_microsecond(v)) for v in WINDOW_BOUNDS]
    if right-left<PROBE_COUNT:
        raise ValueError("Official annotations lack the fixed search support")
    touched={}
    def header(k):
        if k not in touched:
            raw=archive.get(meta["base"]+offsets[k],68)
            info=PAIR["row_header"](raw)
            err=abs((source_clock(raw)-(EPOCH+timedelta(microseconds=times[k]))).total_seconds())
            if err>20e-6 or info["size"]!=sizes[k]:
                raise ValueError("Physical receive clock or packet size does not match annotation")
            touched[k]=(info,err)
        return touched[k][0]

    test=sorted({left,right-1,*[int(v) for v in np.linspace(left,right-1,PROBE_COUNT)]})
    hits=[k for k in test if eligible(header(k))]
    if not hits:
        raise ValueError("No authenticated original IW1 echo in the initial clock search")
    if any(not eligible(header(k)) for k in test if hits[0]<k<hits[-1]):
        raise ValueError("More than one IW1 echo group in the declared time window")
    if eligible(header(left)) or eligible(header(right-1)):
        raise ValueError("The declared clock search does not bracket the full IW1 echo")
    near=hits[0]
    low,high=left,near
    while high-low>1:
        at=(high+low)//2
        if eligible(header(at)):
            high=at
        else:
            low=at
    first=high
    low,high=hits[-1],right-1
    while high-low>1:
        at=(high+low)//2
        if eligible(header(at)):
            low=at
        else:
            high=at
    last=low
    anchor=header(first)
    pulse_count=last-first+1
    if pulse_count<MIN_PACKETS or header(last)["counter"]-anchor["counter"]!=pulse_count-1:
        raise ValueError("IW1 echo rank or contiguous original transmit count cannot be verified")
    start=(first+last+1)//2-N//2
    if not first<=start<start+N-1<=last:
        raise ValueError("Neutral fixed center window leaves the echo support")
    clocks=[EPOCH+timedelta(microseconds=times[i]) for i in (first,last)]
    return (start,times[start:start+N]), {
        "complete_iw1_pulse_count":pulse_count,"actual_utc_bounds":[t.isoformat() for t in clocks],
        "first_to_last_pri_counts":[anchor["counter"],header(last)["counter"]],
        "packet_headers_read_count":len(touched),"packet_headers_bytes":len(touched)*68,
        "relative_fixed_first_pri":start-first,
        "header_clock_max_error_us":max(t[1] for t in touched.values())*1e6,
        "beam_address_endpoints":[anchor.get("beam"),header(last).get("beam")],
    }


def exact_range(data, expected):
    meta, part=data
    places=[bisect_left(part["clocks"],t) for t in expected]
    if any(k>=len(part["clocks"]) for k in places):
        raise ValueError("Original channel does not contain the expected sensing window")
    if places!=list(range(places[0],places[0]+N)):
        raise ValueError("No complete same-pulse support in the two polarization channels")
    if [part["clocks"][i] for i in places]!=expected or any(part["missing"][i] for i in places):
        raise ValueError("Expected identical timestamps and complete source packets")
    sizes=[part["sizes"][i] for i in places]
    begin=meta["base"]+part["offsets"][places[0]]
    length=sum(sizes)
    return {"inclusive_archive_read_bounds":[begin,begin+length-1],"sizes":sizes,
            "annotation_sha256":part["annotation_sha256"],"annotation_bytes":part["annotation_bytes"],
            "index_sha256":meta["index_sha256"],"measurement_file_bytes":meta["member_bytes"],
            "metadata_transport_bytes":meta["text_and_index_transport_bytes"]}


def acquire(pol, source_plan, expected):
    begin, end=source_plan["inclusive_archive_read_bounds"]
    sizes=source_plan["sizes"]
    if len(sizes)!=N or sum(sizes)!=end-begin+1:
        raise ValueError("Invalid exact committed interval")
    archive=A(URL,cap=2**20)
    fallback=None
    parts=[]
    for start in range(begin,end+1,16_384):
        length=min(16_384,end-start+1)
        try:
            packet=archive.get(start,length)
        except (RequestException, StreamError):
            if fallback is None:
                fallback=A(URL,cap=2**20)
                fallback.http.trust_env=True
            packet=fallback.get(start,length)
        parts.append(packet)
    block=b"".join(parts)
    headers=[]
    error=[]
    for offset, length_one, stamp in zip(accumulate(sizes,initial=0),sizes,expected):
        packet=block[offset:offset+68]
        h=PAIR["row_header"](packet)
        if (h["rx"],h["swath"],h["signal"],h["error"],h["size"]) != ((0 if pol=="vv" else 1),10,0,0,length_one):
            raise ValueError("Scientific packet channel, swath or type left the predeclared IW1 box")
        e=abs((source_clock(packet)-(EPOCH+timedelta(microseconds=stamp))).total_seconds())
        if e>20e-6:
            raise ValueError("Science packet does not agree with absolute annotation time")
        headers.append(h)
        error.append(e)
    if any(b["counter"]-a["counter"]!=1 for a,b in zip(headers,headers[1:])):
        raise ValueError("Original science range is missing a physical PRI")
    source={k:v for k,v in source_plan.items() if k!="sizes"} | {
            "bytes":len(block),"sha256":sha256(block).hexdigest(),
            "header_to_annotation_max_error_us":max(error)*1e6}
    return block,headers,source


def matched_filter(iq, reference):
    iq = np.asarray(iq, dtype=np.complex128)
    x = fftconvolve(iq, reference[None, ::-1].conj(), mode="valid", axes=1)
    checks = ((0, 100), (16, x.shape[1]//2), (31, x.shape[1]-101))
    residual = max(abs(x[i,j]-np.vdot(reference,iq[i,j:j+len(reference)])) for i,j in checks)
    return x, residual/abs(x).max()


def decode(blob, receiver):
    from sentinel1decoder import _headers, _sentinel1decoder, constants as C
    from sentinel1decoder.utilities import range_dec_to_sample_rate

    records, payload = [], []
    pos = 0
    while pos < len(blob):
        end=pos+7+int.from_bytes(blob[pos+4:pos+6],"big")
        records.append(_headers.decode_secondary_header(blob[pos+6:pos+68]))
        payload.append(blob[pos+68:end])
        pos=end
    if len(payload)!=N or pos!=len(blob):
        raise ValueError("Incomplete original measurement packet span")
    def stable(field):
        value,={x[field] for x in records}
        return value
    product,swath,rx,baq=map(stable,(C.DATA_TAKE_ID_FIELD_NAME,C.SWATH_NUM_FIELD_NAME,C.RX_CHAN_ID_FIELD_NAME,C.BAQ_MODE_FIELD_NAME))
    if swath!=10 or rx!=receiver or baq not in (12,13,14):
        raise ValueError("Expected actual dual-polarization IW1 FDBAQ source")
    quads=stable(C.NUM_QUADS_FIELD_NAME)
    hz=range_dec_to_sample_rate(stable(C.RANGE_DEC_FIELD_NAME))
    chirp_width=round(hz*stable(C.TX_PULSE_LEN_FIELD_NAME))
    freq=stable(C.TX_PULSE_START_FREQ_FIELD_NAME)
    ramp=stable(C.TX_RAMP_RATE_FIELD_NAME)
    iq=np.asarray(_sentinel1decoder.decode_batched_fdbaq_packets(payload,quads))
    separately=np.asarray([_sentinel1decoder.decode_single_fdbaq_packet(b,quads) for b in payload])
    if not np.array_equal(iq,separately) or iq.shape!=(N,2*quads) or not np.isfinite(iq).all():
        raise ValueError("Packet and batch decode disagree")
    t=np.arange(chirp_width)/hz
    reference=np.exp(2j*np.pi*(freq*t+.5*ramp*t**2))/np.sqrt(chirp_width)
    x,err=matched_filter(iq,reference)
    rd=np.fft.fftshift(np.fft.fft(x*np.hanning(N)[:,None],axis=0,norm="ortho"),axes=0)
    if err>2e-12 or not np.isfinite(rd).all():
        raise ValueError(f"Direct range-compression or Doppler finite-value check failed: normalized error={err}")
    return {"header_datatake":product,"receive_channel":rx,"FDBAQ":baq,"full_raw_iq_shape":list(iq.shape),
            "rd_shape":list(rd.shape),"sample_rate_hz":hz,"native_range_spacing_m":C.SPEED_OF_LIGHT_MPS/(2*hz),
            "pri_s":stable(C.PRI_FIELD_NAME),"rank":stable(C.RANK_FIELD_NAME),"swst_s":stable(C.SWST_FIELD_NAME),
            "chirp_samples":chirp_width,"maximum_normalized_direct_match_error":float(err)}


def write_json(path, body):
    with path.open("x",encoding="utf8",newline="\n") as file:
        file.write(json.dumps(body,indent=2,sort_keys=True,allow_nan=False)+"\n")


def run(preflight_path, resume=False, transport_receipt=None):
    if sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError("The before-science plan changed")
    if resume:
        blob=preflight_path.read_bytes()
        if sha256(blob).hexdigest()!="3e3974f6ea2246f90d127abbd054c697305148d740db9aca223d21dd5b38a2aa":
            raise ValueError("Expected the archived ordinary verified preflight for a resume")
        preflight=json.loads(blob)
        if preflight["protocol_sha256"]!=PROTOCOL_SHA or preflight["source"]!=URL:
            raise ValueError("Preflight for resume is from a different original public product")
    else:
        with ThreadPoolExecutor(2) as pool:
            meta=dict(zip(("vh","vv"),pool.map(annotation_slice,("vh","vv")),strict=True))
        transport=sum(v[0]["text_and_index_transport_bytes"] for v in meta.values())
        if transport>META_CAP:
            raise ValueError("Index and ancillary transport exceeded its declared cap")
        header_reader=A(URL,cap=20_000)
        (_,expected),pulse_plan=plan(meta["vh"],header_reader)
        ranges={p:exact_range(values, expected) for p,values in meta.items()}
        preflight={"protocol_sha256":PROTOCOL_SHA,"source":URL,"physical_receive_window":pulse_plan,
                   "transport_metadata_bytes":transport,"exact_channel_windows":ranges,
                   "expected_times_us_since_2000_utc":expected}
        write_json(preflight_path,preflight)
    expected=preflight["expected_times_us_since_2000_utc"]
    pulse_plan=preflight["physical_receive_window"]
    transport=preflight["transport_metadata_bytes"]
    ranges=preflight["exact_channel_windows"]
    if len(expected)!=N or sum(sum(p["sizes"]) for p in ranges.values())>SCIENCE_CAP:
        raise ValueError("Pre-flight budget or original number of payloads differs from the declared protocol")
    print(json.dumps(pulse_plan),flush=True)
    with ThreadPoolExecutor(2) as pool:
        outputs=dict(zip(("vh","vv"),pool.map(lambda p:acquire(
            p,ranges[p],expected),("vh","vv")),strict=True))
    science_bytes=sum(v[2]["bytes"] for v in outputs.values())
    if science_bytes>SCIENCE_CAP:
        raise ValueError("Physical echo study exceeded its declared cap")
    pairs=zip(outputs["vh"][1],outputs["vv"][1],strict=True)
    keys=("counter","instrument_clock_ticks","native_datatake","range","rank","swst_code","pri_code",
          "decimation","quads","rd_geometry_bytes","cal_sweep_sas")
    for h,v in pairs:
        for key in keys:
            if key in h and h[key]!=v.get(key):
                raise ValueError("Original two-channel pulse clocks, chirps or beams are different")
    report={"protocol_sha256":PROTOCOL_SHA,"official_archive":URL,"physical_receive_window":pulse_plan,
            "used_matched_physical_pri":N,"science_bytes":science_bytes,"total_annotation_transfer_bytes":transport,
            "selected_utc_bounds":[(EPOCH+timedelta(microseconds=t)).isoformat() for t in (expected[0],expected[-1])],
            "absolute_target_points_read":0,"all_original_raw_or_complex_arrays_saved":0,
            "sources":{p:values[2] for p,values in outputs.items()},
            "independent_complete_water_scoreable_km2":0}
    if transport_receipt is not None:
        write_json(transport_receipt,report)
    return report | {"decoded":{p:decode(values[0],0 if p=="vv" else 1) for p,values in outputs.items()}}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--preflight",required=True,type=Path)
    p.add_argument("--resume-preflight",action="store_true")
    p.add_argument("--transport-receipt",type=Path)
    args=p.parse_args()
    result=run(args.preflight,args.resume_preflight,args.transport_receipt)
    write_json(args.output,result)
