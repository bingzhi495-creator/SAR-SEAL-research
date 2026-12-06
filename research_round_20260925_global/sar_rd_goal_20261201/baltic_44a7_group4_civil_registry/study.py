"""Check independent historic AIS/registry coverage on the fixed IW3 group-4 blind grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
BLIND = PUB / "baltic_44a7_group4_blind_transfer"
NEW = runpy.run_path(str(BLIND / "study.py"))
SEARCH = runpy.run_path(str(PUB / "baltic_44a7_group1_blind_water" / "study.py"))
PAST = runpy.run_path(str(PUB / "baltic_44a7_iw3_groups1_4_reference" / "study.py"))
ARCHIVE = runpy.run_path(str(PUB / "baltic_44a7_group1_second_ais" / "check.py"))
REGISTRY = runpy.run_path(str(PUB / "norway_06685c_civil_ferrybox_join" / "known_ais.py"))
DAY = "20241026"
YEAR = int(DAY[:4])


def read(path):
    return json.loads(path.read_bytes())


def geometry(chart):
    published = read(BLIND / "prelock.json")
    assert published["source_sha256"] == sha256((BLIND/"study.py").read_bytes()).hexdigest()
    assert published["unchanged_group1_scan_source_sha256"] == sha256(Path(SEARCH["__file__"]).read_bytes()).hexdigest()
    assert published["unchanged_OS_CFAR_source_sha256"] == sha256(SEARCH["OLD"].read_bytes()).hexdigest()
    target = NEW["admission"](SEARCH, PAST, chart)
    geo, src, native, prod, polygon, water, origin, sizes, _, _, original = target
    assert original == published["previous_geometry_sha256"]
    assert all(item.startswith(f"{DAY[:4]}-{DAY[4:6]}-{DAY[6:]}") for item in native["endpoints"])
    model = runpy.run_path(str(SEARCH["OLD"]))
    available = SEARCH["native_support"](geo, native, prod, water, origin, model["LOS_SPEED"])
    selections, _ = NEW["choose"](SEARCH, native, available, sizes)
    domain, receipts = {}, {}
    for start, cells, component, windows, objects, nbytes in selections:
        pinned = published["registered_stripes"][str(start)]
        digest = SEARCH["fingerprint"](sorted(cells.items()))
        assert (len(cells),len(component),digest,nbytes)==(pinned["cells"],pinned["four_connected_cells"],
                pinned["geometry_and_native_window_sha256"],pinned["compressed_echo_bound"])
        assert sorted([y,x,sizes[y,x]] for y,x in objects)==pinned["object_bytes"]
        assert not (set(domain) & set(cells))
        domain.update(cells)
        receipts[str(start)] = {"condition_water_area_km2":len(cells)*.0625,"grid_cells":len(cells),
                                "fixed_windows":len(windows),"geometry_and_native_window_sha256":digest}
    assert len(domain)==6602 and len(domain)*.0625==published["expected_union_km2"]
    return target, domain, receipts


def qualify(tracks, geo, time, water, domain, polygon, brackets):
    position = runpy.run_path(str(PUB / "denmark_measured_center_ais" / "geometry.py"))["track_position"]

    def cell(point):
        return tuple(np.floor(np.asarray(geo.equal_area(*point))/SEARCH["STEP"]).astype(int))

    def lookup(messages, t):
        return position(messages, t, 30.)[0]

    nominal, fixed = 0, {}
    midpoint = float(time.mean())
    for key, messages in tracks.items():
        initial = lookup(messages, midpoint)
        nominal += int(initial is not None and polygon.covers(Point(*initial)))
        choices = []
        for start in {item[0] for item in domain.values()}:
            center = float((time[start]+time[start+63])/2)
            mid = lookup(messages, center)
            if mid is None:
                continue
            grid = cell(mid)
            if grid not in domain or domain[grid][0]!=start or water[grid][1]!=start:
                continue
            bounds = brackets(messages, center)
            endpoints = [lookup(messages, time[index]) for index in (start,start+63)]
            if bounds is not None and all(p is not None and cell(p)==grid for p in endpoints):
                choices.append((water[grid][0],start,center,bounds))
        if choices:
            best = min(choices,key=lambda options: options[:2])
            fixed[key] = best[1:]
    return fixed, nominal


def study(archive, chart):
    with ThreadPoolExecutor(2) as workers:
        second_job = workers.submit(ARCHIVE["public_projection"])
        params, domain, geom = geometry(chart)
        secondary, secondary_receipt = second_job.result()
    geo, src, native, _, polygon, water, origin, *_ = params
    time = src.EPOCH.timestamp() + native["t"]
    starts = {item[0] for item in domain.values()}
    extent = (float(min(time[i] for i in starts)),float(max(time[i+63] for i in starts)))
    assert ARCHIVE["TIME"][0]<=extent[0]-30 and ARCHIVE["TIME"][1]>=extent[1]+30
    official, truth, old = PAST["refs"](geo,src,{4:(native,{key:water[key] for key in domain},origin,polygon)},archive)
    published = read(BLIND / "ais.json")
    expected = published["official_source_and_union_census"]
    assert truth["stats"][4]==expected["stats"]["4"] and truth["total_distinct_civil_references"]==1
    for field in ("source_url","crc32_of_public_csv","decoded_elapsed_date_prefix_rows","last_decoded_clock_utc"):
        assert truth["official_AIS"][field]==expected["official_AIS"][field]
    baseline = {int(key):(start,center,bracket,speed) for key,start,center,bracket,speed in official[4]}
    assert len(baseline)==1
    qualified, nominal = qualify(secondary,geo,time,water,domain,polygon,old["brackets"])
    common = qualified.keys() & baseline.keys()
    same_window = [key for key in common if qualified[key][0]==baseline[key][0]]
    position = ARCHIVE["get_position"]
    distances = [ARCHIVE["WGS"].inv(*position(qualified[key][2],qualified[key][1]),
                                    *position(baseline[key][2],baseline[key][1]))[2] for key in same_window]
    registry = {}
    with ThreadPoolExecutor(2) as workers:
        calls = {tag: workers.submit(REGISTRY["read_route"], (path,query,"mmsiIds"), baseline.keys())
                 for tag,path,query in (("annual_registry","/api/ais_shipreg/statinfo/for-mmsis-time",{"start":YEAR,"end":YEAR}),
                    ("same_day_static","/api/ais/statinfo/for-mmsis-time",{"start":DAY+"0000","end":DAY+"2359"}))}
        for tag, task in calls.items():
            source, rows = task.result()
            registry[tag] = source | REGISTRY["lookup_types"](rows, baseline.keys())
    original_matching = published["interpreted_reference_scope"]["union"]["all"]
    return {"acquisition_year":YEAR, "actual_group_pulse_utc":native["endpoints"],
            "search_span_utc":[datetime.fromtimestamp(v,timezone.utc).isoformat() for v in extent],
            "verified_original_stripe_geometry":geom,"exact_union_km2":len(domain)*.0625,
            "old_official_ais":truth,"new_public_ais_archival_receipt":secondary_receipt,
            "new_archive_nominal_group_keys":nominal,"new_archive_exact_grid_keys":len(qualified),
            "official_reference_shared_keys":len(common),"same_64_pulse_window_keys":len(same_window),
            "same_window_position_difference_min_max_m":[float(min(distances)),float(max(distances))] if distances else None,
            "new_unclassified_broadcast_keys":len(qualified.keys()-baseline.keys()),
            "prior_fixed_comparison_unmodified":original_matching, "independent_annual_registry_queries":registry,
            "fresh_radar_signal_or_candidates_bytes":0,"identities_or_exact_reference_locations_persisted":False,
            "formal_metrics":None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_public_ais_archive",type=Path)
    parser.add_argument("ordinary_public_ocean_chart",type=Path)
    args = parser.parse_args()
    data = json.dumps(study(args.ordinary_public_ais_archive,args.ordinary_public_ocean_chart), sort_keys=True, indent=2, allow_nan=False)+"\n"
    (HERE/"result.json").write_text(data, encoding="utf-8", newline="\n")
    print(data, flush=True)
