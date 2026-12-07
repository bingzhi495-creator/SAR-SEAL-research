"""Audit instrument clocks for Kiel A9F3 and validate exact focused lineage."""
from argparse import ArgumentParser
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from time import sleep
from types import FunctionType
from xml.etree import ElementTree as ET
from zipfile import ZIP_STORED, ZipFile
import zlib

import requests
from urllib3.exceptions import HTTPError as StreamError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = "https://nbstds.met.no/thredds/fileServer/nbsArchive/S1C/2026/07/14/IW/"
RAW = "S1C_IW_RAW__0SDV_20260714T170008_20260714T170041_008542_010E90_A9F3"
SLC = "S1C_IW_SLC__1SDV_20260714T170011_20260714T170038_008542_010E90_DE88"
START = datetime.fromisoformat("2026-07-14T17:00:21.888977+00:00")
END = datetime.fromisoformat("2026-07-14T17:00:22.763111+00:00")
LABEL = datetime.fromisoformat("2026-07-14T17:00:22+00:00")
WINDOW = (START-timedelta(seconds=.10),START+timedelta(seconds=1.20))
POL = ("vh","vv")
ANCHORS = ((10.1470,54.3215),(10.1455,54.3220),(10.1490,54.3210))
CLOCK_FIELDS = ("instrument_clock_ticks","counter","native_datatake","swath","signal","rank",
                "pri_code","swst_code","decimation","quads","rd_geometry_bytes","cal_sweep_sas")


def nearest(clocks, stamp):
    index = bisect_left(clocks,stamp)
    neighbors = [i for i in (index-1,index) if 0 <= i < len(clocks)]
    if not neighbors:
        raise ValueError("Missing packet annotation for clock matching")
    return min(neighbors,key=lambda i: abs(clocks[i]-stamp))


def paired_sample_offsets(count, camera_offset):
    fixed = {round(index*(count-1)/16) for index in range(17)}
    near = {i for i in range(camera_offset-1,camera_offset+2) if 0 <= i < count}
    return sorted({-1,count} | fixed | near)


def clock_bounds(bounds):
    return {"utc":[t.isoformat() for t in bounds],
            "seconds":(bounds[-1]-bounds[0]).total_seconds(),
            "contains_nominal_camera_label":bounds[0]<=LABEL<=bounds[-1],
            "exposure_minus_label_s_if_inside":[(t-LABEL).total_seconds() for t in bounds]}


def exact_read(url, position, size, archive_size=None):
    last = position+size-1
    expected = re.compile(rf"bytes {position}-{last}/(\d+)")
    for env in (False,True,False,True):
        with requests.Session() as s:
            s.trust_env = env
            s.auth = lambda request: request
            try:
                with s.get(url,stream=True,timeout=(5,11),
                           headers={"Accept-Encoding":"identity","Range":f"bytes={position}-{last}"}) as r:
                    match = expected.fullmatch(r.headers.get("Content-Range",""))
                    if r.status_code==206 and match and archive_size in (None,int(match[1])):
                        data = r.raw.read(size)
                        if len(data)==size:
                            return data
            except (requests.RequestException,StreamError):
                pass
        sleep(.15)
    raise RuntimeError(f"Could not verify public exact archive range {position}-{last}")


def focused_lineage(pair, geo):
    url = ARCHIVE+SLC+".zip"
    archive = pair["StrictArchive"](url,cap=120_000)
    with ZipFile(archive) as z:
        m, = [n for n in z.namelist() if n.endswith("/manifest.safe")]
        manifest = z.read(m)
        members = {}
        for p in POL:
            entry, = [n for n in z.infolist() if Path(n.filename).parent.name=="annotation"
                      and n.filename.endswith(".xml") and f"-iw1-slc-{p}-" in n.filename]
            if entry.compress_type != ZIP_STORED:
                raise ValueError("Expected stored focused annotation for bounded ranges")
            members[p] = (entry,pair["N"]["member_start"](archive,entry))
    total = sum(entry.file_size for entry,_ in members.values()) + archive.transferred
    if total > 2_200_000:
        raise ValueError("Focused metadata budget exceeded")
    doc = ET.fromstring(manifest)
    parents = {Path(x.get("name")).name for x in doc.findall(".//{*}resource") if x.get("role")=="Level-0 Product"}
    tracks = {int(x.text) for x in doc.findall(".//{*}relativeOrbitNumber")}
    if parents!={RAW+".SAFE"} or tracks!={44}:
        raise ValueError(f"Unexpected exact focused archive lineage: {parents}, {tracks}")
    aux = {x.get("role"):Path(x.get("name")).stem for x in doc.findall(".//{*}resource")
           if x.get("role") in ("AUX_INS","AUX_CAL","AUX_PP1","AUX_PRE")}
    channels = {}
    local_time = lambda instant: (instant-START).total_seconds()
    check_point = FunctionType(geo["valid_pixel"].__code__,geo["valid_pixel"].__globals__ | {"seconds":local_time},
                               name="valid_pixel")
    with ThreadPoolExecutor(9) as pool:
        for p,(entry,base) in members.items():
            jobs = [(base+i,min(64_000,entry.file_size-i)) for i in range(0,entry.file_size,64_000)]
            data = b"".join(pool.map(lambda pair: exact_read(url,*pair,archive_size=archive.known_bytes), jobs))
            if zlib.crc32(data)!=entry.CRC:
                raise ValueError(f"Focused annotation CRC disagrees for {p}")
            root = ET.fromstring(data)
            header, info = root.find("./adsHeader"), root.find("./imageAnnotation/imageInformation")
            chart = geo["GEO"]["selected"](root,92683)
            if (chart is None or abs((chart["sensing_first"]-START).total_seconds())>20e-6
                    or [header.findtext(k) for k in ("missionId","swath","polarisation")]!=["S1C","IW1",p.upper()]):
                raise ValueError(f"SLC IW1 physical channel differs for {p}")
            step = float(info.findtext("azimuthTimeInterval"))
            first = chart["first_zero_doppler"]
            last = first+timedelta(seconds=(chart["height"]-1)*step)
            channels[p] = {"annotation_sha256":sha256(data).hexdigest(),"annotation_bytes":len(data),
                           "annotation_crc32_checked":True,"first_sensing_utc":chart["sensing_first"].isoformat(),
                           "first_zero_doppler_utc":first.isoformat(),"last_zero_doppler_utc":last.isoformat(),
                           "safe_absolute_burst_id":chart["absolute_id"],"burst_index_zero_based":chart["index"],
                           "valid_focused_anchor_flags":[check_point(root,chart,pt) for pt in ANCHORS],
                           "production_pri_s":float(root.findtext(".//downlinkValues/pri")),
                           "azimuth_steering_deg_s":float(root.findtext(".//productInformation/azimuthSteeringRate"))}
    return {"archive":url,"read_bytes":total,"input_level0":next(iter(parents)),"relative_orbit":44,
            "manifest_sha256":sha256(manifest).hexdigest(),"channels":channels,"auxiliary":aux,
            "focused_image_bytes_read":0}


class HeaderCache:
    """Deduplicate original packet data; prefetch only registered 68-byte headers."""
    def __init__(self,url,archive_size):
        self.url = url
        self.archive_size = archive_size
        self.reads = {}

    def prefetch(self,addresses):
        addresses = sorted(set(addresses)-self.reads.keys())
        if 68*(len(addresses)+len(self.reads))>40_000:
            raise ValueError("Fixed public packet header budget exceeded")
        with ThreadPoolExecutor(8) as pool:
            values = pool.map(lambda a: exact_read(self.url,a,68,self.archive_size), addresses)
            self.reads.update(zip(addresses, values, strict=True))

    def get(self,address,size):
        if size!=68:
            raise ValueError("Trying to access non-header science")
        if address not in self.reads:
            self.prefetch((address,))
        return self.reads[address]


def raw_clock(pair,native):
    url, window = ARCHIVE+RAW+".zip",{"survey":{"clock_bounds_utc":[t.isoformat() for t in WINDOW]}}
    with ThreadPoolExecutor(3) as pool:
        source_job = pool.submit(pair["StrictArchive"],url,100)
        metadata = dict(zip(POL,pool.map(lambda p:pair["package"](p,url,window),POL),strict=True))
        source = source_job.result()
    data = {p:(m,m["bounded_annotation"]["survey"]) for p,m in metadata.items()}
    cache = HeaderCache(url,source.known_bytes)
    meta,part = data["vh"]
    lo,hi = [bisect_left(part["clocks"],native["utc_microsecond"](t)) for t in WINDOW]
    initial = {lo,hi-1,*[lo+i*(hi-lo-1)//39 for i in range(40)]}
    cache.prefetch(meta["base"]+part["offsets"][i] for i in initial)
    vh_plan = FunctionType(native["plan"].__code__,native["plan"].__globals__ | {"WINDOW_BOUNDS":WINDOW},name="plan")
    _,pulse = vh_plan(data["vh"],cache)
    count = pulse["complete_iw1_pulse_count"]
    times = [datetime.fromisoformat(t) for t in pulse["actual_utc_bounds"]]
    epoch = native["EPOCH"]
    stamps = [native["utc_microsecond"](t) for t in times]
    starts = {}
    excerpt = {}
    for p,(m,part) in data.items():
        i,j = (nearest(part["clocks"],t) for t in stamps)
        if i<=0 or j>=len(part["clocks"])-1 or j-i+1!=count or any(part["missing"][i:j+1]):
            raise ValueError(f"Noncontiguous or damaged {p} acquisition span")
        starts[p] = i
        excerpt[p] = part["clocks"][i:j+1]
    diffs = [b-a for a,b in zip(excerpt["vh"],excerpt["vv"],strict=True)]
    offset = nearest(excerpt["vh"],native["utc_microsecond"](LABEL))
    test = paired_sample_offsets(count,offset)
    cache.prefetch(m["base"]+part["offsets"][starts[p]+k] for p,(m,part) in data.items() for k in test)
    result = {"vh_verified_group":pulse,"geometry_vh":clock_bounds(times),"nearest_camera_pri_index":offset,
              "archive_annotation_difference_us": {"min":min(diffs),"max":max(diffs),
                                                    "nonzero":sum(d!=0 for d in diffs)},
              "raw_header_bytes":68*len(cache.reads),"official_raw_archive":url,
              "ancillary":{p:{"read_bytes":m["text_and_index_transport_bytes"],
                              "annotation_sha256":part["annotation_sha256"],"index_sha256":m["index_sha256"]}
                           for p,(m,part) in data.items()}}
    matched, max_clock_error = [], 0
    try:
        if max(map(abs,diffs))>100:
            raise ValueError("Dual annotations differ by more than the declared 100 us envelope")
        for k in test:
            current = {}
            for p,rx in (("vh",1),("vv",0)):
                m,part = data[p]
                i = starts[p]+k
                raw = cache.get(m["base"]+part["offsets"][i],68)
                h = pair["row_header"](raw)
                err = abs((native["source_clock"](raw)-(epoch+timedelta(microseconds=part["clocks"][i]))).total_seconds())*1e6
                max_clock_error = max(err,max_clock_error)
                valid = h["swath"]==10 and h["signal"]==0 and h["error"]==0 and h["rx"]==rx
                if (valid != (0<=k<count) or err>20 or h["size"]!=part["sizes"][i]):
                    raise ValueError(f"{p} offset {k} failed hardware, swath or boundary validation")
                current[p] = h
            if 0<=k<count:
                h,v = current["vh"],current["vv"]
                failed = [name for name in CLOCK_FIELDS if h[name]!=v[name]]
                if failed or h["counter"]!=pulse["first_to_last_pri_counts"][0]+k:
                    raise ValueError(f"Two actual instrument headers differ at {k}: {failed}")
                matched.append(k)
                if k==offset:
                    result["camera_nearest_packet_range_settings"] = {f:h[f] for f in
                            ("rank","pri_code","swst_code","quads","decimation","beam","rd_geometry_bytes","native_datatake")}
        result["dual_pol_header_status"] = "passed_sampled_physical_pairing"
    except ValueError as failure:
        result["dual_pol_header_status"] = str(failure)
    result["verified_same_physical_pri_offsets"] = matched
    result["requested_dual_pol_header_offsets"] = test
    result["max_sampled_header_vs_channel_annotation_us"] = max_clock_error
    return result


def run():
    pair = runpy.run_path(str(ROOT/"horten_194f_vv_vh_synchronous/pair.py"))
    roc = runpy.run_path(str(ROOT/"warnemunde_97af_native_echo/study.py"))
    geo = runpy.run_path(str(ROOT/"warnemunde_97af_311771_focused_geometry/study.py"))
    results = {"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
               "nominal_cdse_clock":clock_bounds((START,END)),"camera_burn_in_utc":LABEL.isoformat(),
               "live_echo_samples_read_bytes":0,"formal_independent_water_km2":0}
    with ThreadPoolExecutor(2) as pool:
        tasks = {pool.submit(focused_lineage,pair,geo):"focused",pool.submit(raw_clock,pair,roc):"native"}
        for task in as_completed(tasks):
            name = tasks[task]
            try:
                results[name] = task.result()
            except Exception as failure:
                results[name] = {"unverified":str(failure)}
            print(name,json.dumps(results[name],allow_nan=False),flush=True)
    return results


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    target = cli.parse_args().output
    result = run()
    with target.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
