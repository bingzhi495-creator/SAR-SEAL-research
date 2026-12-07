"""Verify raw pulse clocks and focused support of one public civilian Kiel observation."""
from argparse import ArgumentParser
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType
from xml.etree import ElementTree as ET
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = "https://nbstds.met.no/thredds/fileServer/nbsArchive/S1C/2026/07/02/IW/"
RAW_SAFE = "S1C_IW_RAW__0SDV_20260702T170008_20260702T170040_008367_0108E3_EB63"
SLC_SAFE = "S1C_IW_SLC__1SDV_20260702T170010_20260702T170037_008367_0108E3_4641"
BURST, ABS_BURST = 92683, 17969887
POL = ("vh", "vv")
START = datetime.fromisoformat("2026-07-02T17:00:21.123062+00:00")
CATALOG_END = datetime.fromisoformat("2026-07-02T17:00:24.208452+00:00")
LABEL = datetime.fromisoformat("2026-07-02T17:00:22+00:00")
ANCHORS = ((10.1470, 54.3215), (10.1455, 54.3220), (10.1490, 54.3210))
CLOCK_FIELDS = ("instrument_clock_ticks", "counter", "native_datatake", "swath",
                "signal", "rank", "pri_code", "swst_code", "decimation", "quads",
                "rd_geometry_bytes", "cal_sweep_sas")


def timing_comparison(label, bounds):
    return {"bounds_utc": [t.isoformat() for t in bounds],
            "burn_in_label_inside": bounds[0] <= label <= bounds[-1],
            "required_exposure_minus_burn_in_seconds": [(t-label).total_seconds() for t in bounds]}


def focused(pair, focus):
    """Read original ZIP metadata without requesting any image tiles."""
    archive = pair["StrictArchive"](BASE + SLC_SAFE + ".zip", cap=2_000_000)
    with ZipFile(archive) as z:
        manifest_name, = [n for n in z.namelist() if n.endswith("/manifest.safe")]
        manifest = z.read(manifest_name)
        members = {p: next(n for n in z.namelist() if Path(n).parent.name == "annotation"
                           and n.endswith(".xml") and f"-iw1-slc-{p}-" in n) for p in POL}
        xml = {p: z.read(name) for p, name in members.items()}
    doc = ET.fromstring(manifest)
    parents = {Path(x.get("name")).name for x in doc.findall(".//{*}resource")
               if x.get("role") == "Level-0 Product"}
    orbits = {int(n.text) for n in doc.findall(".//{*}relativeOrbitNumber")}
    if parents != {RAW_SAFE + ".SAFE"} or orbits != {44}:
        raise ValueError(f"Unexpected exact offline lineage or relative orbit: {parents}, {orbits}")
    result = {"manifest_sha256": sha256(manifest).hexdigest(), "native_parent": next(iter(parents)),
              "relative_orbit": 44, "archive_metadata_bytes": archive.transferred, "channels": {}}
    for pol, data in xml.items():
        root = ET.fromstring(data)
        chart = focus["GEO"]["selected"](root, BURST)
        header = root.find("./adsHeader")
        identity = {"absolute_burst_id": chart["absolute_id"] if chart else None,
                    "first_sensing_utc": chart["sensing_first"].isoformat() if chart else None,
                    "burst_index": chart["index"] if chart else None,
                    "mission_id": header.findtext("missionId"), "polarisation": header.findtext("polarisation")}
        if (chart is None or abs((chart["sensing_first"]-START).total_seconds())>.000020
                or chart["index"] != 3 or header.findtext("missionId") != "S1C"
                or header.findtext("swath") != "IW1" or header.findtext("polarisation") != pol.upper()):
            raise ValueError(f"The original {pol} focused IW1 identity differs: {identity}")
        first = chart["first_zero_doppler"]
        interval = float(root.findtext(".//imageInformation/azimuthTimeInterval"))
        last = first + timedelta(seconds=(chart["height"]-1)*interval)
        model = FunctionType(focus["seconds"].__code__, focus["seconds"].__globals__ | {"EPOCH": START},
                             name="seconds")
        try:
            checker = FunctionType(focus["valid_pixel"].__code__,
                                   focus["valid_pixel"].__globals__ | {"seconds": model},
                                   name="valid_pixel")
            anchors = [checker(root, chart, p) for p in ANCHORS]
        except (KeyError, ValueError) as failure:
            anchors = {"status": "unverified", "failure": str(failure)}
        result["channels"][pol] = {"annotation_bytes": len(data), "xml_sha256": sha256(data).hexdigest(),
                                   "burst_index": chart["index"], "absolute_burst_id_in_safe": chart["absolute_id"],
                                   "absolute_burst_id_in_asf": ABS_BURST,
                                   "first_sensing_utc": chart["sensing_first"].isoformat(),
                                   "focused_zero_doppler": timing_comparison(LABEL, (first,last)),
                                   "valid_focused_anchor_flags": anchors}
    return result


def raw_clocks(native, pair):
    """Verify the true co-timed IW1 receive group without accessing echo samples."""
    window = (START-timedelta(seconds=.10), START+timedelta(seconds=1.20))
    url = BASE+RAW_SAFE+".zip"
    archive = native["A"](url, cap=40_000)
    windows = {"survey": {"clock_bounds_utc": [v.isoformat() for v in window]}}
    with ThreadPoolExecutor(2) as pool:
        by_pol = dict(zip(POL, pool.map(lambda p: pair["package"](p,url,windows), POL), strict=True))
    pairs = {p: (a,a["bounded_annotation"]["survey"]) for p,a in by_pol.items()}
    env = native["plan"].__globals__ | {"WINDOW_BOUNDS": window}
    fixed_plan = FunctionType(native["plan"].__code__, env, name="plan")
    (_, _), pulse = fixed_plan(pairs["vh"], archive)
    stamps = [native["utc_microsecond"](datetime.fromisoformat(t)) for t in pulse["actual_utc_bounds"]]
    epoch = native["EPOCH"]
    print("verified_vh_receive_group", json.dumps(pulse, allow_nan=False), flush=True)
    def nearest(clocks, stamp):
        right = bisect_left(clocks, stamp)
        neighbors = [i for i in (right-1,right) if 0 <= i < len(clocks)]
        if not neighbors:
            raise ValueError("No individual packet annotation available to match")
        return min(neighbors, key=lambda i: abs(clocks[i]-stamp))

    indexes = {p:[nearest(part["clocks"], stamp) for stamp in stamps] for p,(_,part) in pairs.items()}
    count = pulse["complete_iw1_pulse_count"]
    for p, limits in indexes.items():
        _, part = pairs[p]
        if not (0 < limits[0] <= limits[1] < len(part["clocks"])-1 and limits[1]-limits[0]+1 == count):
            raise ValueError("Two independently stored channel annotations do not span the same count")
        if any(part["missing"][limits[0]:limits[1]+1]):
            raise ValueError("The bounded channel has independently annotated missing frames")
    hv = pairs["vh"][1]["clocks"][indexes["vh"][0]:indexes["vh"][1]+1]
    vv = pairs["vv"][1]["clocks"][indexes["vv"][0]:indexes["vv"][1]+1]
    clock_diff = max(abs(a-b) for a,b in zip(hv,vv,strict=True))
    if clock_diff > 2:
        raise ValueError(f"Two original channel timing grids differ by {clock_diff} microseconds after nearest matching; "
                         f"VH endpoints {hv[0]},{hv[-1]}; VV endpoints {vv[0]},{vv[-1]}")
    largest_header_diff = 0.
    source_take_ids = set()
    for k in (-1,0,count//4,count//2,3*count//4,count-1,count):
        group = {}
        expected_echo = 0 <= k < count
        for p, rx in (("vh",1),("vv",0)):
            offset = indexes[p][0]+k
            meta, part = pairs[p]
            raw = archive.get(meta["base"]+part["offsets"][offset],68)
            parsed = pair["row_header"](raw)
            error = abs((native["source_clock"](raw)-(epoch+timedelta(microseconds=part["clocks"][offset]))).total_seconds())
            largest_header_diff = max(error,largest_header_diff)
            is_echo = parsed["swath"]==10 and parsed["signal"]==0 and parsed["error"]==0 and parsed["rx"]==rx
            if (error>20e-6 or parsed["size"]!=part["sizes"][offset] or is_echo!=expected_echo):
                raise ValueError(f"{p} sampled packet lacks its declared receive clock or expected IW1 identity")
            group[p] = parsed
        if expected_echo:
            lhs,rhs=group["vh"],group["vv"]
            source_take_ids.add(lhs["native_datatake"])
            if (any(lhs[key]!=rhs[key] for key in CLOCK_FIELDS)
                    or lhs["counter"]!=pulse["first_to_last_pri_counts"][0]+k):
                raise ValueError("Two actual packet headers disagree on physical sampling")
    if len(source_take_ids) != 1:
        raise ValueError("Datatake header identity changes inside the fixed echo group")
    bounds = [epoch+timedelta(microseconds=s) for s in (hv[0],hv[-1])]
    return {"pulse_group": pulse, "instrument_datatake_code": next(iter(source_take_ids)), "received_clock": timing_comparison(LABEL, bounds),
            "receive_span_seconds": (bounds[-1]-bounds[0]).total_seconds(),
            "native_dual_pol_count": count, "raw_header_transfer_bytes": archive.transferred,
            "dual_pol_sentinel_offsets_checked": 7, "max_channel_annotation_difference_us": clock_diff,
            "sampled_hardware_clock_vs_annotation_error_us": largest_header_diff*1e6,
            "channel_metadata": {p:{"transfer_bytes": m["text_and_index_transport_bytes"],
                                    "annotation_sha256": part["annotation_sha256"],
                                    "index_sha256": m["index_sha256"]}
                                 for p,(m,part) in pairs.items()}}


def run():
    pair = runpy.run_path(str(ROOT/"horten_194f_vv_vh_synchronous/pair.py"))
    focus = runpy.run_path(str(ROOT/"warnemunde_97af_311771_focused_geometry/study.py"))
    native = runpy.run_path(str(ROOT/"warnemunde_97af_native_echo/study.py"))
    with ThreadPoolExecutor(2) as pool:
        tasks = {"focused_lineage":pool.submit(focused,pair,focus),
                 "native_verified":pool.submit(raw_clocks,native,pair)}
        reports = {}
        names = {task:name for name,task in tasks.items()}
        for task in as_completed(names):
            name = names[task]
            try:
                reports[name] = task.result()
            except Exception as failure:
                reports[name] = {"status": "unverified", "error": str(failure)}
            print(name, json.dumps(reports[name], allow_nan=False), flush=True)
    return reports | {"protocol_sha256": sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                      "archive_range_root": BASE, "raw_safe": RAW_SAFE, "slc_safe": SLC_SAFE,
                      "camera_burn_in_utc": LABEL.isoformat(),
                      "nominal_catalog_duration": timing_comparison(LABEL,(START,CATALOG_END)),
                      "raw_waveform_bytes_read": 0, "formal_independent_water_km2": 0}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    record = run()
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False)+"\n")
