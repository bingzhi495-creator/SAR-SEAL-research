"""Check EB0C's old water mask against two official port-area proxy points."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
from urllib.parse import parse_qs, urlsplit

import shapely
from pyproj import Transformer
from shapely.geometry import Point, box, shape
from shapely.ops import transform, unary_union


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STEP = 250
COAST_GUARD = 350
PROJECT = Transformer.from_crs(4326, 6933, always_xy=True)


def read(path):
    return json.loads(path.read_bytes())


def time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def fingerprint(document):
    canonical = json.dumps(document, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def local_ocean(features, footprint):
    clip = box(*footprint.bounds).buffer(.025)
    pieces = []
    for feature in features:
        polygon = shape(feature["geometry"])
        if box(*polygon.bounds).intersects(clip):
            pieces.append(shapely.make_valid(polygon).intersection(clip))
    return transform(PROJECT.transform, shapely.segmentize(unary_union(pieces), .01))


def compare(data):
    registration = read(PUBLIC / "finland_eb0c_fixed_positive_blind" / "prelock.json")
    original = read(PUBLIC / "finland_eb0c_fixed_positive_blind" / "blind.json")
    oulu = read(PUBLIC / "oulu_eb0c_portnet_presence" / "receipt.json")
    metadata = data / "independent_public_coastal_pairs"
    ordinary_map = data / "independent_pass_inventory" / "catalog_cache" / "ocean.json"
    zones = metadata / "zones.bin"
    if not zones.is_file():
        raise FileNotFoundError("The public zone snapshot must already be available for offline replay")
    fiches = read(metadata / "matched.geojson")["features"]
    footprints = {int(row["properties"]["index"]): row for row in fiches}
    chart_bytes = ordinary_map.read_bytes()
    chart_digest = sha256(chart_bytes).hexdigest()
    features = json.loads(chart_bytes)["features"]
    old_water = runpy.run_path(str(PUBLIC / "independent_public_coastal_pairs" / "screen.py"))
    jurisdiction = old_water["masks"](metadata, data)["FIN"]
    coordinates = {}
    for label, row in oulu["port_domains"]["anchor_footprints"].items():
        param = parse_qs(urlsplit(row["source"]["url"]).query)
        coordinates[label] = tuple(map(float, param["point"][0].split(",")))

    footprints_result = {}
    for key, registered in registration["actual_groups"].items():
        feature = footprints[int(key)]
        assert fingerprint(feature) == registered["official_geom_subset_sha256"]
        assert chart_digest == registered["chart"]["sha256"]
        assert feature["properties"]["swath"] == "IW2"
        nominal = shape(feature["geometry"])
        water = nominal.intersection(jurisdiction)
        ocean = local_ocean(features, water)
        limited = transform(PROJECT.transform, shapely.segmentize(water, .01)).intersection(
            ocean.buffer(-COAST_GUARD))
        points = {}
        for name, (lon, lat) in coordinates.items():
            q = Point(lon, lat)
            point = Point(*PROJECT.transform(lon, lat))
            east, north = math.floor(point.x / STEP) * STEP, math.floor(point.y / STEP) * STEP
            cell = box(east, north, east + STEP, north + STEP)
            points[name] = dict(
                inside_nominal_burst=nominal.covers(q),
                inside_jurisdiction_and_chart_water=jurisdiction.covers(q),
                inside_clipped_ocean_before_guard=ocean.covers(point),
                distance_to_necessary_legacy_water_mask_epsg6933_m=round(limited.distance(point), 6),
                inside_necessary_legacy_water_mask=limited.covers(point),
                full_grid_cell_in_necessary_legacy_water_mask=limited.covers(cell),
                grid_cell_intersection_area_m2=round(limited.intersection(cell).area, 6),
            )
        footprints_result[key] = dict(swath="IW2", first_registered_start_row=min(map(int, registered["per_window"])),
                                      supported_cells=registered["supported_cells"], points=points)

    source = oulu["port_domains"]["anchor_footprints"]["OR"]["granules"]
    burst, = [row for row in source if "VV" in row["title"]]
    new_wave = oulu["wave"]
    assert new_wave["group"] == 1 and new_wave["contiguous_echo_packets"] == 32
    assert burst["id"] == "G2988786797-ASF"
    time_difference = (time(new_wave["first_last_packet_utc"][0]) - time(burst["utc"][0])).total_seconds() * 1e6
    first_start = footprints_result["1"]["first_registered_start_row"]
    leaves = [(int(k["source"].split("/")[-2]), int(k["source"].split("/")[-1])) for k in new_wave["echo_chunks"]]
    assert leaves == [(0, 6), (0, 7), (0, 8)]
    start_lag = 6 * 1500
    range_step = 299792458 / (2 * new_wave["range_sample_rate_hz"])
    union = registration["union_supported_km2"]
    assert union == original["actual_search_km2"] == 278.625
    overlap = sum(v["supported_cells"] for v in footprints_result.values()) - registration["union_supported_cells"]
    return dict(
        snapshot_sha256={"ocean": chart_digest, "marine_regions": sha256(zones.read_bytes()).hexdigest()},
        old_main_groups=footprints_result,
        old_two_group_union_km2=union, old_group_overlap_cells=overlap, old_group_overlap_km2=overlap * (STEP**2) / 1e6,
        old_projected_grid_spacing_m=STEP, old_projected_coast_guard_m=COAST_GUARD,
        group1_port_area_proxy_points_passing_necessary_old_grid_condition=sum(
            v["full_grid_cell_in_necessary_legacy_water_mask"] for v in footprints_result["1"]["points"].values()),
        wave_alignment=dict(first_IW2_VV_CMR_UMM_start_utc=burst["utc"][0],
                            first_public_packet_utc=new_wave["first_last_packet_utc"][0],
                            first_packet_minus_full_precision_UMM_microseconds=round(time_difference, 4),
                            new_proof_pulse_interval_start_inclusive_stop_exclusive=[0, 32],
                            old_first_pulse_interval_start_inclusive_stop_exclusive=[first_start, first_start + 64],
                            first_interval_overlap_pulses=max(0, min(32, first_start + 64) - first_start),
                            new_proof_lag_interval_start_inclusive_stop_exclusive=[start_lag, start_lag + 512],
                            old_comparability_claimed_for_legacy_detector=False,
                            lag_sample_spacing_m=range_step,
                            first_to_last_new_lag_span_m=(new_wave["range_cells"] - 1) * range_step),
        hypothetical_zero_false_alarm_95pct_per_1000_km2=-math.log(.05) * 1000 / union,
        new_formally_scored_area_km2=0,
        new_formally_scored_vessels=0,
        scientific_read_bytes_new=0,
        scored_berth_hull_or_detector_output=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    result = compare(opts.data_root)
    path = HERE / "results.json"
    if opts.verify:
        if result != read(path):
            raise ValueError("The offline mask and line-of-acquisition comparison differs")
        print("Verified old masks, support receipts, and group-1 raw lag and time arithmetic offline.")
    else:
        with path.open("x", encoding="utf-8") as output:
            output.write(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
