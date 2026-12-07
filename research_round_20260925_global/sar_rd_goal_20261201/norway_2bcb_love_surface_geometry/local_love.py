"""Localize the public LoVe Node 1 surface proxy in actual 2BCB VH packets."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = Path(os.environ.get("SAR_RD_PUBLIC", HERE.parent))
REFERENCE = PUBLIC / "norway_2bcb_love_acoustic_admission"
GEOMETRY = PUBLIC / "norway_2bcb_survey_geometry"
BUDGET = 8 << 20


def coordinates(body):
    def field(name):
        found = re.search(rb'class="' + name.encode() + rb'">\s*([-+\d.]+)\s*</div>', body)
        if found is None:
            raise ValueError(f"Missing public NMDC coordinate {name}")
        return float(found[1])
    lat, north = field("Southernmost_Latitude"), field("Northernmost_Latitude")
    lon, east = field("Westernmost_Longitude"), field("Easternmost_Longitude")
    if north != lat or east != lon:
        raise ValueError("NMDC publishes a region instead of one station point")
    return lon, lat


def covers(samples, start, stop, chirp_length, clearance):
    return min(samples) - clearance >= start and max(samples) + clearance < stop - chirp_length + 1


def model_discrepancy(geometry, orbit, plan, point, height, band):
    q = plan["source_parameters"]
    lower, upper = (datetime.fromisoformat(t) for t in plan["packet_utc_bound"])
    receive = (lower - geometry["T0"]).total_seconds() + np.arange(64)*q["pri"]
    receive[-1] = (upper - geometry["T0"]).total_seconds()
    pulse = receive - q["rank"]*q["pri"]
    trajectory = geometry["xyz"](point, height) - orbit(pulse)
    vel = orbit(pulse, 1)
    alpha = np.rad2deg(np.arcsin(np.sum(trajectory*vel, axis=1) /
                               (np.linalg.norm(trajectory, axis=1)*np.linalg.norm(vel, axis=1))))
    first = (geometry["BASE"]["GPS"] + timedelta(seconds=q["coarse_time"]-18+q["fine_time"]) -
             geometry["T0"]).total_seconds()
    center = first + (plan["shape"][0]-1) * q["pri"]/2
    nominal = (receive-center) * band["nominal_steering_deg_per_s"]
    discrepancy = alpha - nominal
    return {f"{b:+.2f}": float(np.max(np.abs(discrepancy-b))) for b in (-.05, 0., .05)}


def run():
    reference = runpy.run_path(str(REFERENCE / "probe.py"))
    geometry = runpy.run_path(str(GEOMETRY / "measure.py"))
    body, station_receipt = reference["read"](reference["NMDC"], 50_000)
    exact = coordinates(body)
    previous = json.loads((REFERENCE / "receipt.json").read_bytes())["sources"]["love_2bcb"]
    rough = previous["site_wgs84"]
    station = reference["query"](previous["raw_concept"], "031DC6", "2019-06-10T05:28:56Z",
                                 "2019-06-10T05:29:41Z", exact, "G3053869139-ASF")
    with ThreadPoolExecutor(max_workers=3) as pool:
        orbit_job, production_job, height_job = (pool.submit(f, *args) for f,args in
            ((geometry["orbit_data"], ()), (geometry["production"], ()), (geometry["site_height"], (exact,))))
        orbit, orbit_receipt = orbit_job.result()
        doc, bands, production_receipts = production_job.result()
        height, height_receipt = height_job.result()

    p = geometry["group_plan"](12, orbit, exact, height, bands)
    q = geometry["group_plan"](12, orbit, rough, height, bands)
    planned_echo_bytes = 800_000 * (len(p["roi_chunks"]) + len(q["roi_chunks"]))
    metadata = [station_receipt, station["raw_receipt"], station["point_query_receipt"],
                orbit_receipt, height_receipt, *production_receipts, *p["meta"], *q["meta"]]
    budget = sum(row["bytes"] for row in metadata) + planned_echo_bytes
    if budget > BUDGET:
        raise ValueError("Registered read exceeds 8 MiB")
    for plan in (p, q):
        lo, hi = plan["range_window"]
        if not all(covers(x["range"], lo, hi, plan["chirp_n"], 81) for x in plan["positions"].values()):
            raise ValueError("Registered RD control falls outside planned measured support")
    assert (p["shape"], p["source_parameters"]["swath_number"]) == ([1410, 19618], 12)
    with ThreadPoolExecutor(max_workers=2) as pool:
        real, approx = list(pool.map(geometry["native_read"], (p, q)))
    exact_utc = [datetime.fromisoformat(v) for v in real["selected_packet_UTC_support"]]
    interval = station["matched_polarizations"]["VH"]["catalogue_window_utc"]
    new_time_match = reference["utc"](interval["BeginningDateTime"]) <= exact_utc[0] <= exact_utc[1] <= reference["utc"](interval["EndingDateTime"])
    assert new_time_match
    distances = geometry["xyz"](exact, height) - geometry["xyz"](rough, height)
    def report(plan, result, site):
        return result | {"modeled_max_absolute_azimuth_error_deg_by_pointing_bias": model_discrepancy(
            geometry, orbit, plan, site, height, bands["IW3"])}
    receipts = metadata + [a for result in (real, approx) for a in result["echo_receipts"]]
    return dict(exact_nmdc_station_wgs84=exact, previously_rounded_station_wgs84=rough,
        station_position_difference_m=float(np.linalg.norm(distances)), sea_surface_ellipsoid_height_m=height,
        source_station=station, point_source=station_receipt, precise_orbit_receipt=orbit_receipt,
        production_receipts=production_receipts, vertical_datum_receipt=height_receipt,
        exact_site=report(p, real, exact), rounded_site_control=report(q, approx, rough),
        known_byte_budget=BUDGET, accounted_science_and_metadata_bytes=sum(row["bytes"] for row in receipts),
        packet_window_inside_official_slc_catalogue_interval=new_time_match,
        local_updated_vessel_truth_count=0, formally_scored_water_km2=0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "receipt.json")
    args = parser.parse_args()
    result = run()
    result["protocol_sha256"] = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    args.output.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
