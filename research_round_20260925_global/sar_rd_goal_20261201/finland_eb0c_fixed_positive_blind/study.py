"""Admit and blind-scan the full finite water support of two Finnish IW2 groups."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import md5, sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import re
import runpy
import sys
from types import FunctionType
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from pyproj import Geod, Transformer
from scipy.optimize import linear_sum_assignment
from shapely.geometry import shape


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FIN = BASE/"independent_public_coastal_pairs"
APRIL = BASE/"denmark_0674b9_groups15_18_blind_rd"/"study.py"
CAL = "S1B_AUX_CAL_V20190514T090000_G20210104T140612"
CAL_URL = "https://sar-mpc.eu/download/3c8b7c8d-d3de-4381-a19d-7611fb8734b9/"
CAL_MD5 = "63ab4c33f71da79bcec6bcd901120b4d"
GRD = "S1B_IW_GRDH_1SDV_20210922T154943_20210922T155008_028813_03704F_4E82"
RAW = "S1B_IW_RAW__0SDV_20210922T154939_20210922T155012_028813_03704F_EB0C.SAFE"
ORB = "S1B_OPER_AUX_POEORB_OPOD_20211012T112335_V20210921T225942_20210923T005942.EOF"
BUCKET = "s1b-iw-raw-s-vv-20210922t154939-20210922t155012-028813-03704f.zarr"
REMOTE = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"+BUCKET
EPOCH = datetime(2021, 9, 22, 15, 49, 39, tzinfo=timezone.utc)
EARTH = Geod(ellps="WGS84")
GROUPS = (1, 4)
CAP = 48 << 20
RADII = (120,200,240)
GRID = 250
WGS_LOCAL = Transformer.from_crs(4326,32635,always_xy=True)
GRID_LOCAL = Transformer.from_crs(6933,32635,always_xy=True)


def read(path):
    return json.loads(path.read_bytes())


def digest(body):
    return sha256(body).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


def stable(value):
    return digest(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode())


def write(name, value):
    path = HERE/name
    raw = (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Immutable {name} differs")
    if not path.exists():
        path.write_bytes(raw)
    return digest(raw)


def local_xml(folder, name, src):
    p = folder/name
    body = p.read_bytes()
    receipts = read(folder/(name+".json"))
    if digest(body) != receipts["sha256"]:
        raise ValueError(f"Unexpected public cache contents for {name}")
    return src.xml_bytes(body), receipts


def production(data, src, geo, config):
    root = data/"finnish_independent_sea"/"private"
    folder = root/"official_xml"/GRD
    pres, pr = local_xml(folder,"manifest.safe",src)
    ann, ar = local_xml(folder,"annotation_vv.xml",src)
    names = {x.get("role"):x.get("name").rsplit("/",1)[-1] for x in pres.findall(".//resource")}
    if (names["Level-0 Product"],names["AUX_CAL"]) != (RAW,CAL+".SAFE") or (
            ann.findtext("adsHeader/missionId"),ann.findtext("adsHeader/absoluteOrbitNumber"),
            ann.findtext("adsHeader/polarisation"),ann.findtext("adsHeader/missionDataTakeId")) != (
                "S1B","28813","VV",str(int("03704F",16))):
        raise ValueError("Verified production GRD is not bound to Finnish Level-0 EB0C")
    ins_file = root/(names["AUX_INS"].removesuffix(".SAFE")+"_instrument.xml")
    ins_bytes = ins_file.read_bytes()
    ins = src.xml_bytes(ins_bytes)
    cal_zip, cr = src.read(CAL_URL, 625139)
    if len(cal_zip) != 625139 or md5(cal_zip).hexdigest() != CAL_MD5:
        raise ValueError("CAL archive bytes differ from official MPC inventory")
    with ZipFile(BytesIO(cal_zip)) as z:
        name = CAL+".SAFE/data/s1b-aux-cal.xml"
        if z.getinfo(name).file_size > 7_000_000:
            raise ValueError("Calibration XML exceeds bounds")
        cal = src.xml_bytes(z.read(name))
    ins_swath, = [x for x in ins.iter("swathParams") if x.findtext("swath")=="IW2"]
    ins_pol, = [x for x in ins.iter("internalCalibrationParams")
                if x.findtext("swath")=="IW2" and x.findtext("polarisation")=="VV"]
    az, = [x.find("azimuthAntennaPattern") for x in cal.iter("calibrationParams")
           if x.findtext("swath")=="IW2" and x.findtext("polarisation")=="VV"]
    down, = [x.find("downlinkValues") for x in ann.iter("downlinkInformation") if x.findtext("swath")=="IW2"]
    replica, = [x.find("referenceReplica") for x in ann.iter("replicaInformation") if x.findtext("swath")=="IW2"]
    fs = float(down.findtext("rangeDecimation/samplingFrequencyAfterDecimation"))
    if replica.findtext("chirpSource") != "Nominal" or not 50e6<fs<60e6:
        raise ValueError("Invalid production sampled axis")
    geo.FS = fs
    gain = np.fromstring(az.findtext("values"),sep=" ")
    angle = (np.arange(gain.size)-gain.size//2)*float(az.findtext("azimuthAngleIncrement"))
    ephemeris = root/ORB
    orbit = config["orbital"](ephemeris)
    return dict(orbit=orbit, suppression=float(ins.findtext(".//deltaTSuppr")),
                replica=float(replica.findtext("timeDelay")),bias=float(ins_pol.findtext("swstBias")),
                carrier=float(ann.findtext(".//radarFrequency")),sweep=float(ins_swath.findtext("radarParams/azimuthSteeringRate")),
                cal_angle=angle,cal_gain=gain,fs=fs,rank=int(down.findtext("rank")),pri=float(down.findtext("pri"))), dict(
        source_GRD=GRD, source_ship_references_loaded=False, source_lineage_L0=RAW,
        annotation_vv=ar, manifest=pr, ins_public_filename=ins_file.name, ins_sha256=digest(ins_bytes),
        cal_archive=cr, cal_archive_md5=CAL_MD5, orbit_filename=ORB, orbit_sha256=file_hash(ephemeris),
        steering_IW2_deg_per_s=float(ins_swath.findtext("radarParams/azimuthSteeringRate")),
        actual_state_count=len(orbit.x), selected_zeros=0)


def headers(src,g):
    base = REMOTE+f"/burst_{g}/"
    body, ar = src.read(base+"echo/zarr.json",4200)
    m = json.loads(body)
    rows,cols = m["shape"]
    sy,sx = m["chunk_grid"]["configuration"]["chunk_shape"]
    if ((rows,cols,sy,sx,m["data_type"],m["zarr_format"]) != (1548,23996,97,1500,"complex64",3)
            or m["codecs"][0]["configuration"]["endian"] != "little" or m["codecs"][1]["name"] != "zstd"):
        raise ValueError("Exact public IW2 array mode changed")
    raw, rp = src.read(base+"zarr.json?finland_whole_header=3300000",3300000,prefix=3300000)
    packets = src.packets(raw,rows)
    q = packets[0]
    terms = ("swath_number","range_decimation","rank","swst","pri","tx_pulse_start_freq",
             "tx_ramp_rate","tx_pulse_length","samples_per_line")
    if (q["swath_number"],q["range_decimation"],q["samples_per_line"]) != (11,11,cols):
        raise ValueError("Invalid Finnish archive packet pulse")
    for i,p in enumerate(packets):
        if (any(p[k]!=q[k] for k in terms) or p["pri_count"]!=q["pri_count"]+i or not p["sync_marker_valid"]
                or p["error_flag"] or p["signal_type_name"]!="echo"):
            raise ValueError(f"Group {g} packet configuration or continuity changed")
    t = np.array([p["coarse_time"]-src.GPS_AT_EPOCH+p["fine_time"] for p in packets])
    err = abs(np.diff(t)-q["pri"])
    starts = [y*sy+(sy-64)//2 for y in range(rows//sy)]
    keep = [s for s in starts if err[s:s+63].max()<=1/65536]
    fs = 4*37.53472224e6*4/11
    chirp = round(q["tx_pulse_length"]*fs)
    return dict(t=t,q=q,base=base,block_shape=(sy,sx),starts=keep,rows=rows,cols=cols,fs=fs,
                chirp=chirp,native_bins=cols-chirp+1,dr=299792458./(2*fs)), [ar,rp]


def geometry(data, src, geo, prod, native, chart, fixed, nor, gate, transfer, b27):
    dataset = data/FIN.name
    nominal = {f["properties"]["index"]:f for f in read(dataset/"matched.geojson")["features"]}
    if len(nominal)!=36 or not (dataset/"zones.bin").is_file():
        raise ValueError("Need admitted ordinary public Finland water boundaries and ASF footprints")
    import screen
    water = screen.masks(dataset,data)["FIN"]
    sources, receipts = {}, {}
    held = nor | {"RSH": np.array([-gate["GUARD"],gate["GUARD"]])}
    for g, (n, header_receipts) in native.items():
        feat = nominal[g]
        props = feat["properties"]
        outline = shape(feat["geometry"])
        footprint = outline.intersection(water)
        if footprint.is_empty or props["swath"]!="IW2" or props["pulses"] != n["rows"] or props["footprint_iou"]<.99:
            raise ValueError("Unmatched verified Finnish footprint")
        if abs(n["t"][0]-src.sec(props["first_measured_utc"]))>.00001 or abs(prod["fs"]-n["fs"])>.01 or (
                prod["rank"]!=n["q"]["rank"] or abs(prod["pri"]-n["q"]["pri"])>1e-12):
            raise ValueError("Official clock or array constants disagree")
        ocean, cr = geo.load_ocean(chart,footprint.bounds)
        grid, windows, origin = group_windows(geo, prod, n, geo.grid(footprint,ocean,GRID))
        measured = fixed["complete_guard_cells"](geo,transfer,n,prod,grid,origin,nor,gate["GUARD"])
        plans = b27["qualify_plans"]({"geo":geo},transfer,held,n,prod,measured,origin)
        if sum(len(p["bounds"]) for p in plans.values()) != len(measured):
            raise ValueError("The fixed detector and geometry do not share exactly the same covered cells")
        sizes, inv = b27["inventory"](src,n)
        objects = {x for p in plans.values() for x in p["pieces"]}
        receipts[g] = dict(official_geom_subset_sha256=stable(feat), chart=cr, header_receipts=header_receipts,
            catalogue=inv, windows=len(plans), geometry_cells=len(grid), supported_cells=len(measured),
            support_cells_and_windows_sha256=stable(sorted((x,y,w) for (x,y),(_,w) in measured.items())),
            planned_raw_objects=len(objects), planned_echo_bytes=sum(sizes[k] for k in objects),
            plan_sha256=stable([(s,p["bounds"].tolist(),[(y,x,sizes[y,x]) for y,x in p["pieces"]])
                                for s,p in sorted(plans.items())]),
            per_window={s:{"available_wet_cells_before_guard":windows[s],"scanned_cells":len(p["bounds"]),
                           "objects":len(p["pieces"])} for s,p in plans.items()})
        sources[g] = (n,measured,origin,plans,sizes,objects)
    return sources,receipts


def group_windows(geo, prod, native, cells):
    t, q = native["t"], native["q"]
    rank = q["rank"]*q["pri"]
    delay = prod["suppression"]-prod["replica"]-prod["bias"]
    origin = geo.C/2*(rank+q["swst"]+delay)
    centre = t[0]+(len(t)-1)*q["pri"]/2
    points = geo.xyz(*geo.inverse(cells[:,0,None]*GRID+np.array([0,0,GRID,GRID]),
                                 cells[:,1,None]*GRID+np.array([0,GRID,0,GRID])))
    low,high = geo.crossings(prod["cal_angle"],prod["cal_gain"],6)
    limits = {3:geo.crossings(prod["cal_angle"],prod["cal_gain"],3),6:(low,high)}
    chosen = {}
    counts = {}
    for s in native["starts"]:
        whole = t[s:s+64]
        w = dict(time=whole,tx_time=whole-rank,alternate_tx_time=whole-rank-q["swst"],nominal_r0=origin,
                 r0=geo.C/2*(rank+q["swst"]),range_axis=(native["dr"],(native["native_bins"]-2)*native["dr"]),
                 center_timing=centre)
        mid = whole[31]
        _,off = geo.two_way(prod["orbit"],points,np.array([mid-rank]))
        directional = off[:,:,0]-prod["sweep"]*(mid-centre)
        eligible = (directional.min(1)>=low+.05)&(directional.max(1)<=high-.05)
        inds = np.flatnonzero(eligible)
        hits,_ = geo.support(cells[inds].reshape(-1,2),GRID,w,prod,limits)
        passed = hits["beam6_all_offsets"]
        counts[s] = len(passed)
        for i in inds:
            key = tuple(int(v) for v in cells[i])
            choice = float(abs(directional[i].mean())),s
            if key in passed and (key not in chosen or choice<chosen[key]):
                chosen[key] = choice
    return chosen,counts,origin


def assess(sources, data, src, geo, arms):
    import finland
    from daily_archive import acquire
    cache = data/FIN.name
    for name in ("end.bin","record.bin","2021-09-22-metadata.deflate","2021-09-22-location.deflate"):
        if not (cache/name).is_file():
            raise ValueError("Missing admitted ordinary exact daily Finnish archive")
    proof = acquire(cache)
    clocks, classes, quality = finland.load_day(cache)
    groups = {}
    for mode in ("receiver","reported_second"):
        tr = {k:v for k,v in clocks[mode].items() if k in classes}
        for span in (15,30):
            union = {}
            for g,(n,cells,*_) in sources.items():
                for start in n["starts"]:
                    if not any(s==start for _,s in cells.values()):
                        continue
                    t = src.EPOCH.timestamp()+n["t"][[start,start+63]]
                    first = finland.at(tr,t[0],span)
                    last = finland.at(tr,t[-1],span)
                    mid = t.mean()
                    middle = finland.at(tr,mid,span)
                    for key in first.keys() & last.keys() & middle.keys():
                        p = middle[key]
                        c = tuple(np.floor(np.asarray(geo.equal_area(*p))/GRID).astype(int))
                        if c not in cells or cells[c][1]!=start:
                            continue
                        if any(tuple(np.floor(np.asarray(geo.equal_area(*v))/GRID).astype(int))!=c
                               for v in (first[key],last[key])):
                            continue
                        ts = np.array(sorted(tr[key]))
                        j = np.searchsorted(ts,mid)
                        if not 0<j<len(ts) or ts[j]==mid or len(tr[key][ts[j-1]])!=1 or len(tr[key][ts[j]])!=1:
                            continue
                        a,b = (next(iter(tr[key][n])) for n in ts[j-1:j+1])
                        speed = EARTH.inv(*a,*b)[2]/(ts[j]-ts[j-1])
                        union.setdefault(key,{})[g,start] = (*WGS_LOCAL.transform(*p),speed)
            rows = list(union.values())
            moving = [i for i,windows in enumerate(rows) if any(x[2]>=.51444444 for x in windows.values())]
            shares = {}
            for method, alarms in arms.items():
                d = np.full((len(rows),len(alarms)),np.inf)
                for i, windows in enumerate(rows):
                    for j,(_,g,s,_,_,e,n) in enumerate(alarms):
                        p = windows.get((g,s))
                        if p is not None:
                            d[i,j] = np.hypot(p[0]-e,p[1]-n)
                def qualify(r, matrix):
                    yes = matrix<=r
                    i,j = linear_sum_assignment(np.where(yes,matrix,1e9))
                    return int(yes[i,j].sum())
                shares[method] = {r:dict(all_matches=qualify(r,d),moving_matches=qualify(r,d[moving])) for r in RADII}
            groups[f"{mode}_{span}"]=dict(strict_unique=len(rows),moving_1kn=len(moving),
                per_group_contacts={g:sum(bool({k[0] for k in w}&{g}) for w in rows) for g in sources}, arms=shares)
    return dict(source=proof,public_daily_archive_quality=quality,cohorts=groups,
                authoritative_complete_vessel_truth=False,formal_work_point_scored=False,references_saved=False)


def run(data,only_plan):
    sys.path.insert(0,str(FIN))
    static = runpy.run_path(str(FIN/"partial_static_rd.py"))
    april = runpy.run_path(str(APRIL))
    fixed, old, b27, _, _, gate, transfer, nor, dan = april["modules"]()
    src, geo = dan["src"], dan["geo"]
    src.EPOCH = EPOCH
    src.GPS_AT_EPOCH = (EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
    orig_scan=transfer["scan"]
    scan=FunctionType(orig_scan.__code__,orig_scan.__globals__ | {"TO_LOCAL":GRID_LOCAL})
    transfer=transfer | {"scan":scan}
    cache = data/"independent_pass_inventory"/"catalog_cache"
    read_source=src.read
    with patch.object(src,"read",lambda *a,**k:april["retry"](read_source,*a,**k)):
        with ThreadPoolExecutor(max_workers=4) as pool:
            p = pool.submit(production,data,src,geo,static)
            f = {g:pool.submit(headers,src,g) for g in GROUPS}
            prod,p_receipt = p.result()
            native = {g:v.result() for g,v in f.items()}
        sources,groups=geometry(data,src,geo,prod,native,cache/"ocean.json",fixed,nor,gate,transfer,b27)
        planned=sum(v["planned_echo_bytes"] for v in groups.values())
        union=set.union(*(set(v[1]) for v in sources.values()))
        lock=write("prelock.json",dict(protocol_sha256=file_hash(HERE/"PROTOCOL_ZH.md"),
            source_sha256=file_hash(Path(__file__)),fixed_detector_sha256=file_hash(fixed["HERE"]/"study.py"),
            positive_group_prior_sha256=file_hash(FIN/"partial_civilian_rd.json"),
            earlier_group0_archive_shape=[656,23726],earlier_group0_azimuth_chunk=41,
            actual_groups=groups,production=p_receipt,planned_echo_bytes=planned,echo_cap_bytes=CAP,
            union_supported_cells=len(union),union_supported_km2=len(union)*.0625,
            prior_public_AIS_summary_used_only_to_select_source_bursts=True,
            new_waveform_or_individual_AIS_before_plan=False))
        print("Planned",[(g,v["supported_cells"],v["planned_echo_bytes"]) for g,v in groups.items()],
              "union",len(union),"planned",planned, "lock",lock,flush=True)
        if only_plan or not 0<planned<=CAP:
            return
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={g:pool.submit(fixed["scan_group"],g,b27,nor,gate,transfer,{"geo":geo},src,prod,sources[g])
                  for g in GROUPS}
            results={g:v.result() for g,v in jobs.items()}
    names=results[GROUPS[0]][0].keys()
    arms={}
    totals={}
    for name in names:
        arms[name],totals[name]=nor["dedup"]([v for g in GROUPS for v in results[g][0][name]])
        totals[name]["alarm_sha256"]=transfer["array_digest"](arms[name])
    blind=write("blind.json",dict(prelock_sha256=lock,echo_read_before_reference=True,actual_search_km2=len(union)*.0625,
        per_group={g:v[1] for g,v in results.items()},merged=totals,individual_alarms_saved=False))
    print("Blind",blind,{k:v["final_blind_alerts"] for k,v in totals.items()},flush=True)
    result=assess(sources,data,src,geo,arms)
    write("ais.json",{"blind_sha256":blind}|result)
    print("AIS",result["cohorts"],flush=True)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data_root",type=Path)
    p.add_argument("--plan-only",action="store_true")
    a=p.parse_args()
    run(a.data_root,a.plan_only)
