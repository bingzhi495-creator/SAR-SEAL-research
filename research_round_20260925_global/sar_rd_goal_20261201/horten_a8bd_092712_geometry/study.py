"""Audit exact A8BD-IW3 burst lineage and common two-reference receive support."""
import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import md5, sha256
from io import BytesIO
from itertools import accumulate
from pathlib import Path
import json
import runpy
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
from shapely.geometry import Point

BASE = Path(__file__).resolve().parent.parent
TAKE = "015480"
BURST = 92712
PARENT = "S1C_IW_RAW__0SDV_20261205T170125_20261205T170157_010642_015480_A8BD"
FOCUSED = "S1C_IW_SLC__1SDV_20261205T170127_20261205T170155_010642_015480_4283"
PREFIX = "https://nbstds.met.no/thredds/fileServer/nbsArchive/S1C/2026/12/05/IW/"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
IDS = {"VV":"G4441008447-ASF", "VH":"G4441008527-ASF"}
C = 299792458
F_REF = 37534722.24
SUPPRESSION = 320 / (8 * F_REF)
MIN_RANGE_MARGIN_M = 200
AXIS_MARGIN_DEG = .05
HEIGHTS = (-25., 0., 25.)
TRANSFORM = Transformer.from_crs("EPSG:4979","EPSG:4978",always_xy=True)


def source(folder, script):
    return runpy.run_path(str(BASE / folder / script))


NATIVE = source("horten_moss_exact_native_focus_access", "native.py")
GEO = source("horten_moss_slc_annotation_geometry", "probe.py")
REFERENCES = source("horten_moss_iw311802_position_interface", "position_interface.py")
SPAN = NATIVE["SPAN"]
utc = GEO["utc"]
START = utc("2026-12-05T17:01:45.372392Z")
CDSE_END = utc("2026-12-05T17:01:46.271659Z")
CMR_END = utc("2026-12-05T17:01:48.488615Z")
EPOCH = START.replace(minute=0, second=0, microsecond=0)


def seconds(clock):
    return (clock-EPOCH).total_seconds()


def exact_focused():
    archive = NATIVE["Archive"](PREFIX + FOCUSED + ".zip", cap=2_000_000)
    with ZipFile(archive) as z:
        manifest, = [item for item in z.namelist() if item.endswith("/manifest.safe")]
        vh, = [item for item in z.namelist() if "/annotation/" in item
               and Path(item).name.startswith("s1c-iw3-slc-vh-") and item.endswith(".xml")]
        focused_tiff, = [item for item in z.infolist() if item.filename.endswith("/" + Path(vh).stem + ".tiff")]
        manifest_bytes = z.read(manifest)
        xml = z.read(vh)
    tree = ET.fromstring(manifest_bytes)
    resources = tree.findall(".//{*}resource")
    parents = {Path(node.get("name")).name for node in resources if node.get("role") == "Level-0 Product"}
    if parents != {PARENT + ".SAFE"}:
        raise ValueError("Focused annotation lacks the exact A8BD parent in the manifest")
    auxiliaries = {key:[Path(node.get("name")).stem for node in resources if node.get("role") == f"AUX_{key}"][0]
                   for key in ("INS","CAL")}
    root = ET.fromstring(xml)
    chart = GEO["selected"](root, BURST)
    if chart["sensing_first"] != START or chart["absolute_id"] != 22856452:
        raise ValueError("Exact IW3 focused annotation differs")
    measurements = {"member_bytes":focused_tiff.file_size,"zip_stored":focused_tiff.compress_type == 0}
    proof = {"zip":archive.url, "http_range_status":206, "level0_manifest_parents":sorted(parents),
             "manifest_sha256":sha256(manifest_bytes).hexdigest(), "focused_vh_annotation_member":Path(vh).name,
             "focused_vh_annotation_bytes":len(xml), "focused_vh_annotation_sha256":sha256(xml).hexdigest(),
             "archive_ranges_total_bytes":archive.transferred,"focused_measurement":measurements,
             "index_zero_based":chart["index"],"absolute_burst":chart["absolute_id"],
             "focused_first_zero_doppler_utc":chart["first_zero_doppler"].isoformat(),
             "sensing_first_utc":chart["sensing_first"].isoformat(),"auxiliaries":auxiliaries,
             "focused_valid_lines":sum(value >= 0 for value in chart["first_valid_sample"])}
    return root, chart, proof


def catalogues():
    query = {"$filter":"BurstId eq 92712 and SwathIdentifier eq 'IW3' "
             "and ContentDate/Start ge 2026-12-05T17:01:30Z and ContentDate/Start lt 2026-12-05T17:02:05Z",
             "$top":20}
    published, read = GEO["observation_catalogue"](CDSE, query)
    rows = [r for r in published["value"] if FOCUSED + ".SAFE" in str(r)]
    if len(rows) != 2:
        raise ValueError("CDSE did not return two exact focused polarisations")
    cdse = [(utc(r["ContentDate"]["Start"]),utc(r["ContentDate"]["End"])) for r in rows]
    if any(x != (START, CDSE_END) for x in cdse):
        raise ValueError("Unexpected CDSE exact burst time")
    cmr = {}
    for pol, id_ in IDS.items():
        found, read_cmr = GEO["observation_catalogue"](CMR, {"concept_id":id_})
        exact, = found["items"]
        if exact["meta"]["concept-id"] != id_:
            raise ValueError("Unexpected exact CMR record")
        record = exact["umm"]
        clock = record["TemporalExtent"]["RangeDateTime"]
        assert list(map(utc,(clock["BeginningDateTime"],clock["EndingDateTime"]))) == [START, CMR_END]
        cmr[pol] = {"metadata":read_cmr,"id":id_,"clock":clock}
    return {"cdse":read,"cdse_records":len(rows),"cdse_span":[START.isoformat(),CDSE_END.isoformat()],
            "asf":cmr,"asf_minus_cdse_end_s":(CMR_END-CDSE_END).total_seconds()}


def exact_auxiliary(kind, name):
    family, receipt = GEO["observation_catalogue"]("https://sar-mpc.eu/api/v1/", {"product_name":name})
    item, = family["results"]
    if item["product_name"] != name or item["size"] > 1_200_000:
        raise ValueError("MPC exact auxiliary missing or over budget")
    data, meta = GEO["get_public"](item["remote_url"], 1_200_000)
    if (len(data), "md5:"+md5(data,usedforsecurity=False).hexdigest()) != (item["size"], item["hash"]):
        raise ValueError("Official MPC exact archive checksum mismatch")
    with ZipFile(BytesIO(data)) as z:
        member, = [m for m in z.infolist() if Path(m.filename).name == f"s1c-aux-{kind.lower()}.xml"]
        if member.file_size > 10_000_000:
            raise ValueError("Auxiliary XML expansion exceeds cap.")
        root = ET.fromstring(z.read(member))
    for element in root.iter():
        element.tag = element.tag.split("}")[-1]
    return root, {"listing":receipt,"archive":meta,"product":name}


def instrument(proof):
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {kind:pool.submit(exact_auxiliary,kind,name) for kind,name in proof["auxiliaries"].items()}
        ins, meta_ins = jobs["INS"].result()
        cal, meta_cal = jobs["CAL"].result()
    swath, = [n for n in ins.iter("swathParams") if n.findtext("swath") == "IW3"]
    rate = float(swath.findtext(".//azimuthSteeringRate"))
    lengths = {int(n.findtext("numPri")) for n in ins.iter("isp")
               if n.findtext("swath") == "IW3" and n.findtext("signal") == "Echo"}
    count, = lengths
    biases = {float(n.findtext("swstBias")) for n in ins.iter("internalCalibrationParams")
              if n.findtext("swath") == "IW3"}
    bias, = biases
    pattern, = [n.find("azimuthAntennaPattern") for n in cal.iter("calibrationParams")
                if n.findtext("swath") == "IW3" and n.findtext("polarisation") == "VH"]
    values = np.fromstring(pattern.findtext("values"),sep=" ")
    step = float(pattern.findtext("azimuthAngleIncrement"))
    if len(values) != 401 or not np.isfinite(values).all():
        raise ValueError("IW3 VH antenna pattern malformed")
    axis = (np.arange(len(values))-len(values)//2)*step
    peak = int(np.argmax(values))
    ranges = {}
    for drop in (3,6):
        cut = values[peak] - drop
        lo = np.flatnonzero(values[:peak] < cut)[-1]
        hi = peak + np.flatnonzero(values[peak:] < cut)[0]
        ranges[str(drop)] = [float(np.interp(cut,values[lo:lo+2],axis[lo:lo+2])),
                             float(np.interp(cut,values[hi-1:hi+1][::-1],axis[hi-1:hi+1][::-1]))]
    return {"rate":rate,"expected_echo_pulses":count,"bias_s":bias,"lobe_bounds_deg":ranges,
            "aux_read":{"INS":meta_ins,"CAL":meta_cal}}


def unpack_header(raw):
    if len(raw) != 68 or raw[12:16] != NATIVE["ISP_SYNC"]:
        raise ValueError("Unexpected Sentinel-1 packet sync")
    value = lambda a,b:int.from_bytes(raw[a:b],"big")
    return {"swath":raw[64],"signal":raw[63] >> 4,"beam":value(60,62)&1023,
            "counter":value(33,37),"rank":raw[49]&31,"pri_code":value(50,53),"swst_code":value(53,56),
            "size":value(4,6)+7,"decimation":raw[40],"quads":value(65,67),"error":raw[37]>>7}


def raw_annotation():
    prior = json.loads((BASE/"horten_moss_exact_native_focus_access"/"matched_native_receipt.json").read_bytes())
    fixed, = [r for r in prior["records"] if r["product"] == PARENT and r["polarization"] == "vh"]
    if len(fixed["packet_index"]) != 32 or not fixed["all_packets_match_expected_echo_swath"]:
        raise ValueError("Fixed earlier raw window not found or mismatched")
    archive = NATIVE["Archive"](fixed["url"], cap=1_450_000)
    with ZipFile(archive) as z:
        member, = [name for name in z.namelist() if "-s-vh-" in name and name.endswith("-annot.dat")]
        annotation = z.read(member)
    clocks, sizes, missing = SPAN["read_annotations"](annotation)
    offsets = list(accumulate(sizes,initial=0))
    base = fixed["native_member_archive_offset"]
    start = bisect_left(offsets,fixed["science_outer_range"][0]-base)
    if offsets[start]+base != fixed["science_outer_range"][0]:
        raise ValueError("Raw annotation disagrees with earlier sampled offset")
    utc_at = lambda i:SPAN["EPOCH_ANNOTATION"]+timedelta(microseconds=clocks[i])
    return {"fixed":fixed,"archive":archive,"clocks":clocks,"sizes":sizes,"missing":missing,
            "offsets":offsets,"start":start,"base":base,"utc":utc_at,"annotation_bytes":len(annotation)}


def bounds(raw, beam):
    clocks, start = raw["clocks"],raw["start"]
    count = beam["expected_echo_pulses"]
    around = bisect_left(clocks,SPAN["microseconds"](START-SPAN["EPOCH_ANNOTATION"]))
    near_end = bisect_left(clocks,SPAN["microseconds"](CDSE_END-SPAN["EPOCH_ANNOTATION"]))
    def read(i):
        archive = NATIVE["Archive"](raw["fixed"]["url"],cap=72)
        result = unpack_header(archive.get(raw["base"]+raw["offsets"][i],68))
        if raw["sizes"][i] != result["size"]:
            raise ValueError("Actual header length or quality differs")
        return result, archive.transferred
    # The next swath can share the same PRI. Locate transitions by actual swath and signal, not a slow-time gap heuristic.
    guesses = set(range(around-4,around+5)) | set(range(near_end-5,near_end+6))
    guesses |= set(range(around+count-4,around+count+4))
    guesses |= {start,start+31}
    ids = sorted(guesses)
    with ThreadPoolExecutor(max_workers=6) as pool:
        replies = dict(zip(ids,pool.map(read,ids),strict=True))
    header = {idx:row[0] for idx,row in replies.items()}
    eligible_echo = lambda i:(header[i]["swath"],header[i]["signal"]) == (12,0)
    starts = [i for i in range(around-3,around+5) if eligible_echo(i) and not eligible_echo(i-1)]
    ends = [i for i in sorted(guesses) if i+1 in header and i > start+31
            and eligible_echo(i) and not eligible_echo(i+1)]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("Missing actual IW3 transition near catalogue boundaries: "
                         + repr([(raw["utc"](i).isoformat(),header[i]["swath"],header[i]["signal"]) for i in ids]))
    first, last = starts[0], ends[0]
    if last-first+1 != count:
        raise ValueError(f"Actual {last-first+1} echo headers versus production {count}, clock {raw['utc'](first)} to {raw['utc'](last)}")
    if not all(eligible_echo(i) and not header[i]["error"] for i in (first,last,start,start+31)):
        raise ValueError("Verified fixed sample has an ineligible packet header")
    if any(header[i]["counter"] != header[first]["counter"] + i - first for i in ids if first <= i <= last):
        raise ValueError("Verified endpoints disagree with uninterrupted PRI counts.")
    if not all(raw["missing"][i] == 0 for i in range(first,last+1)):
        raise ValueError("Native annotation flags missing frames in sweep")
    fixed = raw["fixed"]
    short = [raw["utc"](i) for i in range(start,start+32)]
    if [short[i].isoformat() for i in (0,-1)] != fixed["science_utc_bound"]:
        raise ValueError("Current annotation disagrees with already verified compact window.")
    origin, end = raw["utc"](first),raw["utc"](last)
    if not START <= origin < short[0] < short[-1] < end <= CDSE_END:
        raise ValueError(f"Unexpected physical burst clock: {origin}, {end}")
    data = header[start]
    to_return = {"full":[raw["utc"](i) for i in range(first,last+1)],"short":short,
                 "short_offset":start-first,"instrument_fields":data}
    proof = {"actual_echo_endpoints_utc":[origin.isoformat(),end.isoformat()],
             "exact_existing_32_utc":[short[0].isoformat(),short[-1].isoformat()],
             "existing_window_science_sha256":fixed["science_sha256"],
             "physical_echo_pulses":last-first+1,"read_packet_header_count":len(ids),
             "read_packet_header_only_bytes":68*len(ids),"transferred_raw_archive_bytes":raw["archive"].transferred+
                sum(x[1] for x in replies.values()),
             "raw_annotation_bytes":raw["annotation_bytes"],"outer_adjacent_swath_and_signal":[
                 [header[i]["swath"],header[i]["signal"]] for i in (first-1,last+1)],
             "sweep_endpoints_beam_addresses":[header[i]["beam"] for i in (first,last)],
             "short_window_beam_addresses":[header[i]["beam"] for i in (start,start+31)],
             "sweep_pri_counter_endpoints":[header[i]["counter"] for i in (first,last)],
             "range_header":{k:data[k] for k in ("rank","pri_code","swst_code","decimation","quads")}}
    return to_return, proof


def apply_references(consume):
    official = REFERENCES["_load_json"](REFERENCES["ET_DIR"]/"receipt.json", REFERENCES["ET_SHA"])
    previous = REFERENCES["_load_json"](REFERENCES["AIS_DIR"]/"receipt.json", REFERENCES["AIS_SHA"])["scans"][TAKE]
    reader = REFERENCES["_readers"]()
    burst, = official["official_radar_and_aggregate_matches"][TAKE]["records"]
    if {row["id"] for row in burst["concepts"]} != set(IDS.values()) or PARENT+".SAFE" not in {x["name"] for x in burst["parents"]}:
        raise ValueError("Prior official reference binding changed")
    quays = {k:[(q["longitude"],q["latitude"]) for q in v["quays"]] for k,v in official["quays"].items()}
    query = previous["ais"]["parameters"]
    if query["bbox"] != reader.BOX or (query["start"],query["end"]) != reader.QUERIES[TAKE]:
        raise ValueError("Prior AIS query differs")
    _, (current, tracks) = reader.kyst((TAKE, reader.QUERIES[TAKE]))
    geometries = [reader.polygons(id_)[1] for id_ in IDS.values()]
    actual = reader.inspect_burst(burst,geometries,tracks,quays)
    if previous["result"] != actual or previous["ais"]["position_rows_received"] != current["position_rows_received"]:
        raise ValueError("Independent reference aggregate from original provider changed")
    matched = set()
    for trip in burst["brackets"]["actual_two_endpoint_crossing"]:
        dep, arr = (quays[d] for d in trip["direction"])
        lower = START - timedelta(seconds=trip["lower_margin_s"])
        upper = CMR_END + timedelta(seconds=trip["upper_margin_s"])
        (key,_), = reader.pick_candidates(tracks,lower,upper,dep,arr,90,350)
        if key in matched:
            raise ValueError("Duplicate independent reference")
        matched.add(key)
        before = max(row for row in tracks[key] if row[0] < START)
        after = min(row for row in tracks[key] if row[0] > CMR_END)
        def position(clock):
            if not START <= clock <= CMR_END:
                raise ValueError("Requested clock leaves published CMR burst interval")
            frac = (clock-before[0]).total_seconds()/(after[0]-before[0]).total_seconds()
            return reader.interpolate(before[1],after[1],frac)
        for clock in (START,START+(CMR_END-START)/2,CMR_END):
            point = Point(position(clock))
            if not all(any(g.covers(point) for g in group) for group in geometries):
                raise ValueError("Independent reference outside published dual-pol burst polygon")
        consume(position)
    if len(matched) != 2:
        raise ValueError("Expected two distinct civil trip references")
    return {"unique_references":len(matched),"official_burst_coverage_checks":6*len(matched),
            "bounded_ais_positions":current["position_rows_received"],"ais_http":current["http"],
            "ais_bytes":current["bytes"],"verified_ordinary_receipts":2}


def run_geometry(root, chart, raw, beam):
    vectors = GEO["orbit_vectors"](root)
    frames = {row[1] for row in vectors}
    if frames not in ({"Earth Fixed"},{"EARTH_FIXED"}):
        raise ValueError("Unsupported focused orbit frame")
    t = [seconds(v[0]) for v in vectors]
    orbit = CubicHermiteSpline(t,[v[2] for v in vectors],[v[3] for v in vectors],axis=0,extrapolate=False)
    receive = np.array([seconds(clock) for clock in raw["full"]])
    start = raw["short_offset"]
    sl = slice(start,start+32)
    h = raw["instrument_fields"]
    pri = h["pri_code"]/F_REF
    tx1 = receive - h["rank"]*pri - h["swst_code"]/F_REF
    tx2 = receive - h["rank"]*pri
    commanded = h["rank"]*pri + h["swst_code"]/F_REF
    settings = root.find("./generalAnnotation/productInformation")
    focused_fs = float(settings.findtext("rangeSamplingRate"))
    fs = 1.25*F_REF
    rate = float(settings.findtext("azimuthSteeringRate"))
    expected_pri = float(root.findtext(".//downlinkValues/pri"))
    if h["decimation"] != 9 or abs(beam["rate"]-rate)>1e-8 or abs(pri-expected_pri)>1e-8:
        raise ValueError(f"Native IW3 timing/decimation differs: {h['decimation']=}, {beam['rate']=}, {rate=}, {pri=}, {expected_pri=}")
    replica = float(root.findtext(".//referenceReplica/timeDelay"))
    image = root.find("./imageAnnotation/imageInformation")
    focused_origin = float(image.findtext("slantRangeTime"))*C/2
    focused_spacing = float(image.findtext("rangePixelSpacing"))
    adt = float(image.findtext("azimuthTimeInterval"))
    z0 = seconds(chart["first_zero_doppler"])
    n_in = 2*h["quads"]
    n_replica = round(fs*float(root.findtext(".//downlinkValues/txPulseLength")))
    n_out = n_in-n_replica+1
    spacing = C/(2*fs)
    corrections = {"pdu_suppression":SUPPRESSION,
                   "production_sensitivity":SUPPRESSION-replica-beam["bias_s"]}
    origins = {key:(commanded+correction)*C/2 for key,correction in corrections.items()}
    valid = {key:(origin+MIN_RANGE_MARGIN_M,origin+(n_out-1)*spacing-MIN_RANGE_MARGIN_M)
             for key,origin in origins.items()}
    dc_row = min(root.findall(".//dcEstimate"),key=lambda n:abs((utc(n.findtext("fineDceAzimuthStartTime"))-START).total_seconds()))
    dc = np.fromstring(dc_row.findtext("geometryDcPolynomial"),sep=" ")
    dc_centre = float(dc_row.findtext("t0"))
    wavelength = C/float(settings.findtext("radarFrequency"))
    steering = rate*(receive-(receive[0]+receive[-1])/2)
    both = {k:np.ones(len(receive),dtype=bool) for k in ("range","3","6")}
    by_ref = {k:[] for k in both}
    has_focus = []
    range_indices = []
    saw_angles = []

    def measure(resolve):
        ll = np.asarray([resolve(clock) for clock in raw["full"]])
        range_support = np.ones(len(receive),dtype=bool)
        beam_support = {name:np.ones(len(receive),dtype=bool) for name in beam["lobe_bounds_deg"]}
        focus = True
        for height in HEIGHTS:
            xyz = np.column_stack(TRANSFORM.transform(ll[:,0],ll[:,1],np.full(len(ll),height)))
            for tx in (tx1,tx2):
                look_vector = xyz-orbit(tx)
                outgoing = np.linalg.norm(look_vector,axis=1)
                travel = 2*outgoing/C
                for _ in range(4):
                    travel = (outgoing+np.linalg.norm(xyz-orbit(tx+travel),axis=1))/C
                radius = travel*C/2
                for key,(lo,hi) in valid.items():
                    range_support &= (radius >= lo)&(radius <= hi)
                    local = (radius[sl]-origins[key])/spacing
                    range_indices.extend([float(local.min()),float(local.max())])
                velocity = orbit(tx,1)
                speed = np.linalg.norm(velocity,axis=1)
                look = np.rad2deg(np.arcsin(np.einsum("ij,ij->i",look_vector,velocity)/(outgoing*speed)))
                yaw = np.rad2deg(np.arcsin(-np.polynomial.polynomial.polyval(travel-dc_centre,dc)*wavelength/(2*speed)))
                relative = look-steering-yaw
                saw_angles.extend([float(relative[sl].min()),float(relative[sl].max())])
                for name,(lo,hi) in beam["lobe_bounds_deg"].items():
                    beam_support[name] &= (relative >= lo+AXIS_MARGIN_DEG)&(relative <= hi-AXIS_MARGIN_DEG)
            for point in xyz[[start,start+15,start+31]]:
                bracket = (z0-.5,z0+(chart["height"]-1)*adt+.5)
                doppler = lambda x:float((orbit(x)-point)@orbit(x,1))
                if doppler(bracket[0])*doppler(bracket[1]) > 0:
                    focus = False
                    continue
                at_zero = brentq(doppler,*bracket)
                row = int(round((at_zero-z0)/adt))
                col = (np.linalg.norm(orbit(at_zero)-point)-focused_origin)/focused_spacing
                if not 0 <= row < chart["height"]:
                    focus = False
                    continue
                lo,hi = chart["first_valid_sample"][row],chart["last_valid_sample"][row]
                focus &= bool(0 <= lo <= col <= hi)
        has_focus.append(focus)
        row_masks = {"range":range_support}
        row_masks.update({name:mask&range_support for name,mask in beam_support.items()})
        for name,mask in row_masks.items():
            both[name] &= mask
            by_ref[name].append(int(mask[sl].sum()))

    reference = apply_references(measure)
    def describe_mask(mask, counts):
        edges = np.diff(np.r_[False,mask,False].astype(int))
        run_start = np.flatnonzero(edges==1)
        run_stop = np.flatnonzero(edges==-1)
        runs = run_stop-run_start
        max_run = int(runs.max()) if len(runs) else 0
        return {"references_whose_fixed_32_all_supported":sum(n==32 for n in counts),
                "references_with_any_fixed_32_support":sum(n>0 for n in counts),
                "fixed_32_supported_pulses_min_max": [min(counts),max(counts)],
                "fixed_32_simultaneous_supported_pulses":int(mask[sl].sum()),
                "actual_full_sweep_simultaneous_supported_pulses":int(mask.sum()),
                "longest_actual_simultaneous_run_pulses":max_run,
                "number_of_possible_same_sweep_32pulse_starts":int(np.maximum(runs-31,0).sum())}
    # Choose the center of the longest common -3 dB run using geometry before any new waveform read.
    boundaries = np.flatnonzero(np.diff(np.r_[False,both["3"],False]))
    lengths = boundaries[1::2]-boundaries[::2]
    chosen = None
    if len(lengths) and lengths.max() >= 32:
        selected = int(np.argmax(lengths))
        offset = int(boundaries[2*selected] + (lengths[selected]-32)//2)
        chosen = {"offset_from_actual_first_echo_zero_based":offset,"last_offset_inclusive":offset+31,
                  "clock_utc":[raw["full"][i].isoformat() for i in (offset,offset+31)],
                  "selected_from_common_3db_run_without_reading_waveform":True}
    return {"references":reference,"focused_vh_reference_count_with_valid_nominal_support":sum(has_focus),
            "focused_support_short_pulse_reference_checks":len(has_focus)*len(HEIGHTS)*3,
            "phase_space_sensitivity":{name:describe_mask(mask,by_ref[name]) for name,mask in both.items()},
            "geometry_only_next_32_window":chosen,
            "fixed_window_range_bin_envelope_withheld":bool(range_indices),
            "all_modelled_native_ranges_finite":bool(np.isfinite(range_indices).all()),
            "fixed_window_relative_angle_envelope_deg":[min(saw_angles),max(saw_angles)],
            "native_sampling_rate_hz":fs,"focused_sampling_rate_hz":focused_fs,
            "range_bin_spacing_m":spacing,"pulse_interval_s":pri,
            "raw_complex_samples_per_pulse":n_in,"chirp_samples":n_replica,"valid_compressed_columns":n_out,
            "range_origin_variants_m":origins,"edge_margin_m":MIN_RANGE_MARGIN_M,
            "beam_axis_uncertainty_deg":AXIS_MARGIN_DEG,"heights_wgs84_m":HEIGHTS,
            "native_phase_history_new_bytes":0,"focused_complex_new_bytes":0,
            "formal_independently_scoreable_water_km2":0}


def run():
    with ThreadPoolExecutor(max_workers=4) as pool:
        focus_job = pool.submit(exact_focused)
        product_job = pool.submit(catalogues)
        raw_job = pool.submit(raw_annotation)
        root, chart, focused = focus_job.result()
        beam_job = pool.submit(instrument,focused)
        product = product_job.result()
        raw = raw_job.result()
        beam = beam_job.result()
    print("Exact A8BD same-mother SLC, public catalogues and AUX verified.",flush=True)
    packet_clock, raw_proof = bounds(raw,beam)
    print("Actual endpoints verified:", raw_proof["actual_echo_endpoints_utc"], flush=True)
    geometry = run_geometry(root,chart,packet_clock,beam)
    return {"focused":focused,"independent_catalogues":product,"native":raw_proof,
            "production_beam":beam,"geometry":geometry,"scoring_performed":False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    result = run()
    with args.output.open("x",encoding="utf-8") as out:
        out.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")

