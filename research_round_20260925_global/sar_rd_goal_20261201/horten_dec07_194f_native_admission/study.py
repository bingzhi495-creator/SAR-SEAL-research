"""Bounded 194F/IW3 native echo admission with separate official ferry references."""
import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import runpy
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from shapely.geometry import LineString, Point


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
G = runpy.run_path(str(BASE/"horten_a8bd_092712_geometry"/"study.py"))
E = runpy.run_path(str(BASE/"horten_moss_entur_burst_backtest"/"probe.py"))
R = G["REFERENCES"]["_readers"]()
N = G["NATIVE"]
SPAN = G["SPAN"]
UTC = G["utc"]
DAY = "2026-12-07"
TAKE = "015545"
SELECTED = 140335
PARENT = "S1C_IW_RAW__0SDV_20261207T053056_20261207T053128_010664_015545_194F"
FOCUSED = "S1C_IW_SLC__1SDV_20261207T053058_20261207T053126_010664_015545_59B9"
PREFIX = "https://nbstds.met.no/thredds/fileServer/nbsArchive/S1C/2026/12/07/IW/"
PROBES = {140335:("G4442994302-ASF","G4442994330-ASF"),140336:("G4442994300-ASF","G4442994336-ASF")}
AIS_QUERY = ("202612070514","202612070550")
PACKETS = 32
CAP = 1_000_000
EXACT_RANK_COUNT_IW3 = 1410


def read_focused():
    a = N["Archive"](PREFIX+FOCUSED+".zip",cap=2_000_000)
    with ZipFile(a) as z:
        entries = z.namelist()
        m, = [entry for entry in entries if entry.endswith("/manifest.safe")]
        name, = [entry for entry in entries if "/annotation/" in entry and Path(entry).name.startswith("s1c-iw3-slc-vh-")
                 and entry.endswith(".xml")]
        mb = z.read(m)
        xb = z.read(name)
    tree = ET.fromstring(mb)
    raw = {Path(node.get("name")).name for node in tree.findall(".//{*}resource")
           if node.get("role") == "Level-0 Product"}
    if raw != {PARENT+".SAFE"}:
        raise ValueError("SLC manifest lacks exact 194F Level-0 lineage")
    root = ET.fromstring(xb)
    charts = {k:G["GEO"]["selected"](root,k) for k in PROBES}
    if any(v is None for v in charts.values()):
        raise ValueError("Expected two exact IW3 focused bursts")
    summary = {"archive":a.url,"manifest_sha256":sha256(mb).hexdigest(),
               "verified_L0_parents":sorted(raw),"http_exact_ranges":206,
               "archives_read_bytes":a.transferred,"actual_vh_xml_bytes":len(xb),
               "actual_vh_xml_sha256":sha256(xb).hexdigest(),
               "annotations":{k:{"actual_burst_index":v["index"],"absolute_id":v["absolute_id"],
                                 "sensing_time_first_utc":v["sensing_first"].isoformat(),
                                 "zero_doppler_first_utc":v["first_zero_doppler"].isoformat(),
                                 "valid_lines":sum(i>=0 for i in v["first_valid_sample"])}
                              for k,v in charts.items()}}
    return root,charts,summary


def read_raw_metadata():
    a = N["Archive"](PREFIX+PARENT+".zip",cap=1_600_000)
    with ZipFile(a) as z:
        data, = [entry for entry in z.infolist() if "-s-vh-" in entry.filename and entry.filename.endswith(".dat")
                 and not entry.filename.endswith(("-annot.dat","-index.dat"))]
        key = data.filename.removesuffix(".dat")+"-annot.dat"
        streams = z.read(key)
        offset = N["member_start"](a,data)
    clocks,sizes,missing = SPAN["read_annotations"](streams)
    offsets = list(accumulate(sizes,initial=0))
    if offsets[-1] != data.file_size:
        raise ValueError("Annotation does not cover original stored measurement member")
    return {"archive":a,"base":offset,"clocks":clocks,"sizes":sizes,
            "missing":missing,"offsets":offsets,"annot_sha256":sha256(streams).hexdigest(),
            "size":data.file_size,"annotation_bytes":len(streams)}


def catalogues():
    def fetch(id_):
        return id_,R.polygons(id_)
    with ThreadPoolExecutor(max_workers=5) as pool:
        all_polys = dict(pool.map(fetch,(x for deps in PROBES.values() for x in deps)))
        q = {"$filter":"SwathIdentifier eq 'IW3' and (BurstId eq 140335 or BurstId eq 140336) "
             "and ContentDate/Start ge 2026-12-07T05:30:50Z and ContentDate/Start lt 2026-12-07T05:31:20Z"}
        d, proof = G["GEO"]["observation_catalogue"](G["CDSE"],q)
    rows = {}
    for k,count in ((k,[r for r in d["value"] if r["BurstId"] == k]) for k in PROBES):
        if len(count) != 2 or len({(r["ContentDate"]["Start"],r["ContentDate"]["End"]) for r in count}) != 1:
            raise ValueError("Official clock differs between two polarizations")
        rows[k] = dict(count[0]["ContentDate"]) | {"catalog_names":sorted(r["Name"] for r in count)}
    return all_polys, rows, proof


def actual_independent(coverage, catalog, charts, consume=None):
    reg = G["REFERENCES"]
    prior = reg["_load_json"](reg["ET_DIR"]/"receipt.json",reg["ET_SHA"])
    quays = {label:[(v["longitude"],v["latitude"]) for v in rows["quays"]]
             for label,rows in prior["quays"].items()}
    public_quays = {v["id"]:(label,v["longitude"],v["latitude"]) for label,rows in prior["quays"].items()
                    for v in rows["quays"]}
    def ais():
        return R.kyst((TAKE,AIS_QUERY))[1]
    with ThreadPoolExecutor(max_workers=9) as pool:
        ais_job = pool.submit(ais)
        m,v = E["read"](E["ENTUR"],query=E["INDEX"],variables=E["OP"]|{"serviceDate":DAY})
        trips = v["data"]["estimatedVehicleJourneyKeysForCodespaceAndLine"]
        ts = charts[SELECTED]["sensing_first"]
        chosen = [x for x in trips if abs((UTC(x["firstAimedDeparture"])-ts).total_seconds()) <= 2400]
        actual = list(pool.map(E["actual"],((DAY,row) for row in chosen)))
        am, tracks = ais_job.result()

    polygons = {k:[coverage[id_][1] for id_ in ids] for k,ids in PROBES.items()}
    known = {}
    report = {}
    recognized = set()
    for key, chart in charts.items():
        geometry = polygons[key]
        cdse = catalog[key]
        start = UTC(cdse["Start"])
        end = UTC(cdse["End"])
        if chart["sensing_first"] != start:
            raise ValueError("Exact CDSE starts and the sensing clock in same-mother 59B9 differ")
        covered = {label:sum(all(any(p.covers(Point(xy)) for p in group) for group in geometry)
                             for xy in points) for label,points in quays.items()}
        crossing = []
        keys = set()
        for _,_,_,calls in actual:
            dep = [(public_quays[q],d) for q,kind,d in calls if q in public_quays and kind=="departure"]
            arr = [(public_quays[q],d) for q,kind,d in calls if q in public_quays and kind=="arrival"]
            if len(dep) != 1 or len(arr) != 1:
                continue
            (l1,*xy1),before = dep[0]
            (l2,*xy2),after = arr[0]
            if l1 == l2 or not before <= start <= end <= after:
                continue
            route = LineString([xy1,xy2])
            route_ok = all(any(p.covers(route) for p in group) for group in geometry)
            options = R.pick_candidates(tracks,before,after,quays[l1],quays[l2],90,350)
            status = {"terminal_chord_inside_dual_pol":route_ok,"candidate_keys":len(options)}
            if len(options)==1:
                identity,_ = options[0]
                earlier = max((v for v in tracks[identity] if v[0] < start),default=None)
                later = min((v for v in tracks[identity] if v[0] > end),default=None)
                if earlier and later:
                    observations = [v[0] for v in tracks[identity] if start <= v[0] <= end]
                    span = (later[0]-earlier[0]).total_seconds()
                    def position(clock):
                        return R.interpolate(earlier[1],later[1],(clock-earlier[0]).total_seconds()/span)
                    def inside(clock):
                        point = Point(position(clock))
                        return all(any(p.covers(point) for p in group) for group in geometry)
                    status.update({"dual_pol_location_agrees":all(inside(t) for t in (start,start+(end-start)/2,end)),
                                   "fix_gap_s":span,"direct_fixes_inside":len(observations)})
                    if status["dual_pol_location_agrees"]:
                        keys.add(identity)
                        if consume is not None:
                            consume(key,position)
            crossing.append(status)
        recognized.update(keys)
        known[key] = keys
        report[key] = {"port_quays_inside_dual_pol":covered,"crossing_journeys":len(crossing),
                       "one_to_one_public_ais_brackets":sum(r.get("dual_pol_location_agrees",False) for r in crossing),
                       "unique_supported_references":len(keys),
                       "bracketing_fix_gap_s_sorted":sorted(r["fix_gap_s"] for r in crossing if r.get("dual_pol_location_agrees")),
                       "direct_inside_fixes":sum(r.get("direct_fixes_inside",0) for r in crossing),
                       "ais_route_key_count_histogram":{str(n):sum(r["candidate_keys"]==n for r in crossing)
                                                        for n in sorted({r["candidate_keys"] for r in crossing})}}
    eligible = [key for key,value in report.items() if all(value["port_quays_inside_dual_pol"].values())]
    if min(eligible,key=lambda k:charts[k]["sensing_first"]) != SELECTED:
        raise ValueError("Earliest dual-terminal coverage does not agree with the predeclared burst")
    return {"public_ais":am,"entur_public_index":m,"entur_indexed_service_journeys":len(trips),
            "entur_near_clock_journeys_fetched":len(actual),
            "entur_near_actual_snapshots":sum(a[1] for a in actual),"burst_evidence":report,
            "unique_positive_references_across_both_bursts":len(recognized),
            "references_seen_in_both_bursts":len(known[140335]&known[140336])}


def read_single_echo(raw, root, start_limit, end_limit):
    clocks = raw["clocks"]
    epoch = SPAN["EPOCH_ANNOTATION"]
    def clock(i):
        return epoch+timedelta(microseconds=clocks[i])
    guess = bisect_left(clocks,SPAN["microseconds"](start_limit-epoch))
    offsets,base = raw["offsets"],raw["base"]
    def header(i):
        probe = N["Archive"](raw["archive"].url,cap=72)
        return G["unpack_header"](probe.get(base+offsets[i],68))
    est_stop = guess+EXACT_RANK_COUNT_IW3-1
    ids = sorted(set(range(guess-4,guess+5))|set(range(est_stop-5,est_stop+9)))
    with ThreadPoolExecutor(max_workers=7) as pool:
        heads = dict(zip(ids,pool.map(header,ids),strict=True))
    echo = lambda i:(heads[i]["swath"],heads[i]["signal"]) == (12,0)
    start, = [i for i in ids if i-1 in heads and echo(i) and not echo(i-1)]
    end, = [i for i in ids if i+1 in heads and i>start+1 and echo(i) and not echo(i+1)]
    actual = end-start+1
    if actual != EXACT_RANK_COUNT_IW3 or clock(start) < start_limit-timedelta(microseconds=20) or clock(end)>end_limit:
        raise ValueError("Actual full IW3 sweep differs from configured production scope")
    center = start+(actual-PACKETS)//2
    stop = center+PACKETS
    archive = N["Archive"](raw["archive"].url,cap=CAP+4)
    byte_count = offsets[stop]-offsets[center]
    if not 0 < byte_count <= CAP or any(raw["missing"][start:end+1]):
        raise ValueError("Pre-fixed range fails byte or missing-frame checks")
    body = archive.get(base+offsets[center],byte_count)
    check = archive.reads[-1]
    params = []
    for i in range(center,stop):
        blob = offsets[i]-offsets[center]
        row = G["unpack_header"](body[blob:blob+68])
        if row["size"]!=raw["sizes"][i] or (row["swath"],row["signal"],row["error"]) != (12,0,0):
            raise ValueError("Native science range contains an invalid or wrong-swath packet")
        params.append(row)
    if any(z["counter"] != heads[start]["counter"] + i - start
           for i,z in zip(range(center,stop),params,strict=True)):
        raise ValueError("Original science packets disagree with full-sweep counters")
    signals = {tuple(q[k] for k in ("rank","pri_code","swst_code","decimation","quads")) for q in params}
    (rank,pri,swst,dec,quads), = signals
    if dec!=9:
        raise ValueError("Unexpected IW3 range decimation")
    fs = 1.25*G["F_REF"]
    p_s = pri/G["F_REF"]
    if abs(p_s-float(root.findtext(".//downlinkValues/pri"))) > 1e-8:
        raise ValueError("Native PRI differs from concurrent focused production")
    chirp = round(fs*float(root.findtext(".//downlinkValues/txPulseLength")))
    summary = check | {"burst":SELECTED,"radar_utc_first_last":[clock(start).isoformat(),clock(end).isoformat()],
                       "measured_clocks":[clock(i).isoformat() for i in (center,stop-1)],
                       "selected_echo_offsets_inclusive":[center-start,stop-1-start],"same_swath_echoes":len(params),
                       "actual_sweep_echoes":actual,
                       "actual_sweep_boundary_pri_counters":[heads[i]["counter"] for i in (start,end)],
                       "metadata_header_probe_bytes":68*len(ids),"raw_archive_annotation_bytes":raw["annotation_bytes"],
                       "raw_annotation_sha256":raw["annot_sha256"],"raw_member_size":raw["size"],
                       "PRI_s":p_s,"rank":rank,"swst_code":swst,"range_decimation":dec,
                       "native_fs_hz":fs,"slant_range_sample_spacing_m":G["C"]/(2*fs),
                       "raw_complex_samples_per_pulse_expected":2*quads,
                       "range_compressed_valid_cols_expected":2*quads-chirp+1,
                       "native_decoder_evaluated":False}
    return summary


def run():
    with ThreadPoolExecutor(max_workers=4) as pool:
        raw_job = pool.submit(read_raw_metadata)
        focused_job = pool.submit(read_focused)
        catalog_job = pool.submit(catalogues)
        root,charts,focused = focused_job.result()
        polys,cat,cat_proof = catalog_job.result()
        ais_job = pool.submit(actual_independent,polys,cat,charts)
        lower,upper = (UTC(cat[SELECTED][key]) for key in ("Start","End"))
        sampled = read_single_echo(raw_job.result(),root,lower,upper)
        print("Verified new native IW3 science bytes",sampled["bytes"],sampled["measured_clocks"],flush=True)
        ais = ais_job.result()
    return {"focused":focused,"cat_clocks":cat,"cdse_receipt":cat_proof,
            "asf_concepts":{k:[{"id":id_, "meta":polys[id_][0]} for id_ in ids] for k,ids in PROBES.items()},
            "native_science_single_stored_measurement_range":sampled,"independent_references":ais,
            "new_focused_pixel_bytes":0,"formal_scored_water_km2":0,
            "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    opt = cli.parse_args()
    data = run()
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(data["independent_references"]["burst_evidence"],sort_keys=True))

