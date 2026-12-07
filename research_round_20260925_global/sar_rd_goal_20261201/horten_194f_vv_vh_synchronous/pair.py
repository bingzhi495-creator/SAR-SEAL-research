"""Read and audit precisely matched original 194F VV and VH pulses in RAM."""
from argparse import ArgumentParser
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import re
import runpy
from time import sleep
from zipfile import ZipFile
import requests
from urllib3.exceptions import HTTPError as StreamError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
G = runpy.run_path(str(ROOT/"horten_a8bd_092712_geometry"/"study.py"))
N = G["NATIVE"]
SPAN = G["SPAN"]
FIXED = ROOT/"horten_dec07_194f_140336_fixed_recheck"
LOCK_SHA = "7062ca17b9b9dee23510ac46086acfa6a1a57abc7d3da3b6cb42b4daebcc3994"
SCIENCE_SHA = "82e8be9a292d3707a7a28abb8f5ed503f1fde1ef49b852bed282179426a0ff44"
PROTOCOL_SHA = "19d0c3729941176465897022fdb0210ff1c9f07f901700938b3de08acc17eb1e"
ALL_LIMIT, VV_LIMIT = 2_200_000,1_200_000
NP = 32
EPOCH = SPAN["EPOCH_ANNOTATION"]


class StrictArchive(N["Archive"]):
    """Keep the same exact bounded public object reads with persistent verified TLS."""
    def __init__(self,url,cap):
        self.http=requests.Session()
        self.http.trust_env=False
        super().__init__(url,cap)

    def get(self,start,count):
        if start<0 or count<1 or self.transferred+count>self.cap:
            raise ValueError("Exact byte budget exceeded")
        last=start+count-1
        chunk_size=64_000
        if count>chunk_size:
            return b"".join(self.get(i,min(chunk_size,last-i+1))
                            for i in range(start,last+1,chunk_size))
        for trial in range(3):
            try:
                with self.http.get(self.url,timeout=(8,15),stream=True,
                                   headers={"Range":f"bytes={start}-{last}","Accept-Encoding":"identity"}) as reply:
                    if reply.status_code in (429,500,502,503,504):
                        reply.raise_for_status()
                    span=reply.headers.get("Content-Range","")
                    check=re.fullmatch(rf"bytes {start}-{last}/(\d+)",span)
                    if reply.status_code!=206 or check is None:
                        raise ValueError(f"Unexpected public Range response: HTTP {reply.status_code}")
                    data=reply.raw.read(count)
                total=int(check[1])
                if len(data)!=count or self.known_bytes not in (None,total):
                    raise ValueError("Public exact Range size changed")
                self.known_bytes=total
                self.transferred+=len(data)
                self.reads.append({"content_range":span,"bytes":len(data),"sha256":sha256(data).hexdigest()})
                return data
            except (requests.RequestException,StreamError):
                if trial==2:
                    raise
                sleep(trial+.5)


def pinned(name,digest):
    b = (FIXED/name).read_bytes()
    if sha256(b).hexdigest()!=digest:
        raise ValueError(f"The fixed ordinary public file changed: {name}")
    return json.loads(b)


def package(pol,url,windows):
    archive = StrictArchive(url,cap=200_000)
    with ZipFile(archive) as z:
        data, = [n for n in z.infolist() if f"-s-{pol}-" in n.filename and n.filename.endswith(".dat")
                 and not n.filename.endswith(("-annot.dat","-index.dat"))]
        tag = data.filename.removesuffix(".dat")
        annot = z.getinfo(tag+"-annot.dat")
        idx = z.read(tag+"-index.dat")
        annot_base = N["member_start"](archive,annot)
        base = N["member_start"](archive,data)
    index_struct,ann = SPAN["INDEX"],SPAN["ANNOTATION"]
    rawindex = list(index_struct.iter_unpack(idx))
    i0 = rawindex[0][3]
    epoch_difference = SPAN["microseconds"](EPOCH-SPAN["EPOCH_INDEX"])
    scale = SPAN["US_PER_DAY"]
    marks = [(round(r[0]*scale)-epoch_difference,r[3]-i0,r[4]) for r in rawindex]
    if marks[0][1:] != (0,0) or marks[-1][1]+1 != annot.file_size//ann.size:
        raise ValueError("Original annotated ISP count differs from the index map")
    covers={}
    for arm,window in windows.items():
        beg,end=map(datetime.fromisoformat,window["clock_bounds_utc"])
        t_start,t_end=[SPAN["microseconds"](x-EPOCH) for x in (beg,end)]
        mark=max(i for i,r in enumerate(marks) if r[0]<t_start-1000)
        nextmark=next(i for i,r in enumerate(marks) if r[0]>t_end+1000)
        t0,i0,b0=marks[mark]
        t1,i1,b1=marks[nextmark]
        count=(i1-i0+1)*ann.size
        blob=archive.get(annot_base+i0*ann.size,count)
        clocks,sizes,missing=SPAN["read_annotations"](blob)
        offsets=list(accumulate(sizes,initial=b0))
        if abs(clocks[0]-t0)>1000 or abs(clocks[-1]-t1)>1000 or offsets[-2]!=b1:
            raise ValueError("Bounded true annotation bytes disagree with both surrounding index anchors")
        covers[arm]={"clocks":clocks,"sizes":sizes,"missing":missing,"offsets":offsets,
                      "annotation_sha256":sha256(blob).hexdigest(),
                      "annotation_bytes":len(blob),"verified_index_boundary_anchors":2}
    return {"bounded_annotation":covers,"index_sha256":sha256(idx).hexdigest(),"base":base,
            "text_and_index_transport_bytes":archive.transferred,"member_bytes":data.file_size}


def nearest_start(clocks, stamp, expected):
    index = bisect_left(clocks,stamp)
    possibilities = [j for j in (index-1,index) if 0<=j<len(clocks)]
    pos = min(possibilities,key=lambda j:(abs(clocks[j]-stamp),j))
    if abs(clocks[pos]-stamp)>expected:
        return None
    return pos


def row_header(raw):
    fields = G["unpack_header"](raw)
    value = lambda a,b:int.from_bytes(raw[a:b],"big")
    return fields | {"instrument_clock_ticks":value(6,12),"rx":raw[21]&15,
                     "native_datatake":value(16,20),
                     "rd_geometry_bytes":(raw[40:41]+raw[42:59]).hex(),"receiver_gain_code":raw[41],
                     "cal_sweep_sas":raw[59:64].hex()}


def acquire():
    if sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError("The original synchronous analysis protocol changed.")
    lock = pinned("window_lock.json",LOCK_SHA)
    old = pinned("results.json",SCIENCE_SHA)
    url = old["original_archive"]
    provenance = {q:package(q,url,lock["geometry_based_windows"]) for q in ("vh","vv")}
    canonical = {}
    windows = {}
    byte_counts = {}
    for arm, window in lock["geometry_based_windows"].items():
        initial = datetime.fromisoformat(window["clock_bounds_utc"][0])
        utc = SPAN["microseconds"](initial-EPOCH)
        parts={pol:q["bounded_annotation"][arm] for pol,q in provenance.items()}
        indexes = {pol:nearest_start(qu["clocks"],utc,20) for pol,qu in parts.items()}
        if None in indexes.values():
            return {"status":"expected_start_missing","arm":arm,"per_polarization_found_start":{k:v is not None for k,v in indexes.items()}},None
        all_times = {pol:parts[pol]["clocks"][i:i+NP] for pol,i in indexes.items()}
        if len(all_times["vh"])!=NP or len(all_times["vv"])!=NP:
            raise ValueError("Could not find a 32-pulse sequence of each member.")
        final = datetime.fromisoformat(window["clock_bounds_utc"][-1])
        if (all_times["vh"][0],all_times["vh"][-1])!=(utc,SPAN["microseconds"](final-EPOCH)):
            raise ValueError("Published VH times do not match exact ordinary lock")
        delta = [a-b for a,b in zip(all_times["vv"],all_times["vh"],strict=True)]
        if max(map(abs,delta))>20:
            return {"status":"pairing_not_supported_by_actual_clock_annotations","arm":arm,
                    "pulse_pairs_within_20_us":sum(abs(t)<=20 for t in delta),
                    "annotation_vv_minus_vh_bounds_us":[min(delta),max(delta)]},None
        canonical[arm] = {"indices":indexes,"timing":all_times,"annotation_delta_us":delta}
        for pol, pos in indexes.items():
            q = parts[pol]
            count = q["offsets"][pos+NP]-q["offsets"][pos]
            if any(q["missing"][pos:pos+NP]) or count<=0:
                raise ValueError("One selected 32-pulse block has loss or no measurable byte interval.")
            windows[arm,pol] = (provenance[pol]["base"]+q["offsets"][pos],count,q["sizes"][pos:pos+NP])
            byte_counts[pol] = byte_counts.get(pol,0)+count
    if sum(byte_counts.values())>ALL_LIMIT or byte_counts["vv"]>VV_LIMIT:
        return {"status":"exact_byte_preflight_exceeds_budget", "requested_science_bytes":byte_counts},None

    def receive(item):
        key,(start,count,sizes)=item
        archive=StrictArchive(url,cap=count+4)
        science=archive.get(start,count)
        receipt={"content_range":f"bytes {start}-{start+count-1}/{archive.known_bytes}",
                 "bytes":len(science),"sha256":sha256(science).hexdigest()}
        checks=[]
        for a,b in zip(accumulate(sizes,initial=0),sizes):
            h=row_header(science[a:a+68])
            if (h["swath"],h["signal"],h["error"],h["size"])!=(12,0,0,b):
                raise ValueError("Input window failed exact IW3 echo and declared length checks")
            checks.append(h)
        return key,(science,receipt,checks)

    with ThreadPoolExecutor(4) as pool:
        actual = dict(pool.map(receive,windows.items()))
    measured,query = {},{}
    for arm,values in canonical.items():
        v,h=(actual[arm,p] for p in ("vv","vh"))
        if h[1]!=old["waveform_receipts"][arm]:
            raise ValueError("VH bytes no longer match historical exact receipt.")
        diff = {}
        immutable = ("instrument_clock_ticks","counter","native_datatake","swath","signal","rank","pri_code",
                     "swst_code","decimation","quads","rd_geometry_bytes","cal_sweep_sas")
        for field in immutable:
            diff[field] = sum(a[field]!=b[field] for a,b in zip(v[2],h[2],strict=True))
        same_pairs = sum(all(a[field]==b[field] for field in immutable) and (a["rx"],b["rx"])==(0,1)
                         for a,b in zip(v[2],h[2],strict=True))
        measured[arm] = {"actual_complete_synchronous_sample_geometry_pulse_pairs":same_pairs,
                         "per_packet_mismatch_count":diff,
                         "receive_channels_vv":[*sorted({x["rx"] for x in v[2]})],
                         "receive_channels_vh":[*sorted({x["rx"] for x in h[2]})],
                         "receiver_gain_code_differs":sum(a["receiver_gain_code"]!=b["receiver_gain_code"]
                                                          for a,b in zip(v[2],h[2],strict=True)),
                         "annotation_vv_minus_vh_min_max_us":[min(values["annotation_delta_us"]),max(values["annotation_delta_us"])],
                         "raw_VV":v[1],"raw_VH":h[1]}
        for pol in ("vv","vh"):
            query[arm,pol] = (actual[arm,pol][0],[EPOCH+timedelta(microseconds=t) for t in values["timing"][pol]])
    receipt = {"status":"actual_ranges_read","archive":url,
               "scope":"194F / IW3 140336 / registered 32 main + 32 tail",
               "protocol_sha256":PROTOCOL_SHA,"original_VH_receipt_sha256":SCIENCE_SHA,
               "raw_archive_transfer_science_bytes_by_polarisation":byte_counts,
               "total_unique_raw_packets":4*NP,
               "total_complete_synchronous_pairs":sum(x["actual_complete_synchronous_sample_geometry_pulse_pairs"] for x in measured.values()),
               "window_checks":measured,
               "source_metadata":{p:{k:v[k] for k in ("index_sha256","text_and_index_transport_bytes","member_bytes")}
                                   | {"sampled_ranges":{arm:{k:r[k] for k in ("annotation_bytes","annotation_sha256","verified_index_boundary_anchors")}
                                                        for arm,r in v["bounded_annotation"].items()}}
                                  for p,v in provenance.items()},
               "AIS_or_label_rows_read":0,"formal_independent_water_km2":0}
    return receipt,query


if __name__=="__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("output",type=Path)
    opt=a.parse_args()
    result,_=acquire()
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,sort_keys=True),flush=True)

