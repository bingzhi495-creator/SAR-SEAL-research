"""Check open Santos orbit calibration and bounded acquisition-ordered burst assignment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import gzip
from hashlib import sha256
from itertools import combinations, groupby
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import minimize_scalar


RAW = "S1B_IW_RAW__0SDV_20210216T083028_20210216T083100_025629_030DEF_1684"
TAKE = int("030DEF", 16)
ORBIT = "S1B_OPER_AUX_POEORB_OPOD_20210308T111820_V20210215T225942_20210217T005942.EOF"
BASE = "https://catalogue.dataspace.copernicus.eu/odata/v1/"
AUTHOR = "https://raw.githubusercontent.com/jmfriedt/sentinel1_level0/"
POSITION = AUTHOR + "6a539ba59b2a4820e30e12b792893b63098cd190/position.md"
INDEX = AUTHOR + "f0244e9440b68598e7828163bc2744f8f0e27273/saopaolo/result_length.index.gz"
T0 = datetime.fromisoformat("2021-02-16T08:30:00")
FACILITY_BURSTS = (112914, 112915)


def read(url, cap, *, params=None, interval=None):
    headers = {"Accept-Encoding": "identity"}
    if interval:
        headers["Range"] = f"bytes={interval[0]}-{interval[1]}"
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, params=params, timeout=(6, 12), stream=True, allow_redirects=False,
                         headers=headers) as response:
            data = response.raw.read(cap + 1, decode_content=True)
            if not response.ok or len(data) > cap:
                raise RuntimeError(f"Bounded anonymous response unavailable for {response.url}")
            return data, {"source": response.url, "HTTP": response.status_code, "bytes": len(data),
                          "sha256": sha256(data).hexdigest(), "content_range": response.headers.get("Content-Range")}


def secs(text):
    return (datetime.fromisoformat(text.removesuffix("Z")) - T0).total_seconds()


def fit_positions(position_text, orbit_xml):
    text = position_text.decode()
    assert RAW in text
    endpoints = [[float(re.search(rf"{axis}\({index}\)\s*=\s*(-?\d+\.\d+)", text)[1]) for axis in "XYZ"]
                 for index in ("1", "end")]
    all_states = [ET.fromstring(b) for b in re.findall(rb"<OSV>.*?</OSV>", orbit_xml, re.S)]
    times = [secs(state.findtext("UTC")[4:]) for state in all_states]
    states = [(time, state) for time, state in zip(times, all_states) if -65 <= time <= 130]
    positions = [[float(s.findtext(axis)) for axis in "XYZ"] for _, s in states]
    velocities = [[float(s.findtext(axis)) for axis in ("VX", "VY", "VZ")] for _, s in states]
    curve = CubicHermiteSpline([t for t, _ in states], positions, velocities, extrapolate=False)
    results = []
    for point in endpoints:
        def distance(t):
            return float(np.linalg.norm(curve(t) - point))
        fit = minimize_scalar(distance, bounds=(states[0][0], states[-1][0]), method="bounded",
                              options={"xatol": 1e-8})
        assert fit.success
        second = round(fit.x)
        results.append({"fitted_utc": (T0 + timedelta(seconds=fit.x)).isoformat() + "Z",
                        "fitted_seconds_after_0830": round(fit.x, 9), "fitted_residual_m": fit.fun,
                        "adjacent_integer_utc_residuals_m": {str(t): distance(t) for t in range(second - 1, second + 2)},
                        "orbital_speed_m_per_s": float(np.linalg.norm(curve(fit.x, 1)))})
    return results, {"complete_OSVs": len(times), "available_UTC_span": [all_states[i].findtext("UTC")[4:] + "Z"
                                                                          for i in (0, -1)],
                     "search_window_seconds_after_0830": [states[0][0], states[-1][0]]}


def matching_subsets(windows, bounds, groups, ordinal):
    intersect = [b["BurstId"] for b in windows if secs(b["ContentDate"]["Start"]) <= bounds[1]
                 and secs(b["ContentDate"]["End"]) >= bounds[0]]
    complete = [b["BurstId"] for b in windows if secs(b["ContentDate"]["Start"]) >= bounds[0]
                and secs(b["ContentDate"]["End"]) <= bounds[1]]
    valid = list(combinations(intersect, groups))
    continuous = [selection for selection in valid if selection[-1] - selection[0] == groups - 1]
    return {"bounds_seconds_after_0830": bounds, "overlapping_burst_ids": intersect,
            "fully_contained_burst_ids": complete, "monotone_assignments": len(valid),
            "ordinal_n_candidate_ids": sorted({selection[ordinal - 1] for selection in valid}),
            "continuous_assignments": len(continuous),
            "ordinal_n_if_contiguous": sorted({selection[ordinal - 1] for selection in continuous})}


def run():
    window = ("ContentDate/Start ge 2021-02-16T08:30:20Z and ContentDate/Start le 2021-02-16T08:31:08Z "
              "and SwathIdentifier eq 'IW2' and PolarisationChannels eq 'VV'")
    select = "BurstId,DatatakeID,PlatformSerialIdentifier,AzimuthTime,ContentDate,ParentProductName"
    with ThreadPoolExecutor(max_workers=7) as pool:
        futures = {
            "position_example": pool.submit(read, POSITION, 8_000),
            "archive_echo_index": pool.submit(read, INDEX, 50_000),
            "ASF_anonymous_precise_orbit_segment": pool.submit(
                read, "https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/" + ORBIT, 100_000,
                interval=(1_580_000, 1_679_999)),
            "CDSE_precise_orbit_record": pool.submit(read, BASE + "Products", 10_000,
                                                     params={"$filter": f"Name eq '{ORBIT}'"}),
            "CDSE_native_RAW_record": pool.submit(read, BASE + "Products", 10_000,
                                                   params={"$filter": f"Name eq '{RAW}.SAFE'", "$select": "Id,Name,ContentDate"}),
            "ASF_native_RAW_record": pool.submit(read, "https://cmr.earthdata.nasa.gov/search/granules.umm_json",
                                                  12_000, params={"concept_id": "G2011221315-ASF"}),
            "CDSE_focused_burst_sensing_intervals": pool.submit(read, BASE + "Bursts", 60_000,
                                                                 params={"$filter": window, "$top": 100,
                                                                         "$select": select, "$count": "true"}),
        }
        records = {name: future.result() for name, future in futures.items()}
    blobs = {name: value[0] for name, value in records.items()}
    receipts = {name: value[1] for name, value in records.items()}
    assert receipts["ASF_anonymous_precise_orbit_segment"]["content_range"] == "bytes 1580000-1679999/4409574"
    ephemeris_record, = json.loads(blobs["CDSE_precise_orbit_record"])["value"]
    assert ephemeris_record["Name"] == ORBIT and ephemeris_record["ContentLength"] == 4_409_574
    raw, = json.loads(blobs["CDSE_native_RAW_record"])["value"]
    source, = json.loads(blobs["ASF_native_RAW_record"])["items"]
    af = source["umm"]["TemporalExtent"]["RangeDateTime"]
    assert raw["Name"] == RAW + ".SAFE" and source["umm"]["GranuleUR"] == RAW + "-RAW"
    bounds = (secs(raw["ContentDate"]["Start"]), secs(raw["ContentDate"]["End"]))
    parsed = json.loads(blobs["CDSE_focused_burst_sensing_intervals"])
    assert parsed["@odata.count"] == len(parsed["value"])
    bursts = sorted((b for b in parsed["value"] if b["DatatakeID"] == TAKE and b["PlatformSerialIdentifier"] == "B"),
                    key=lambda b: b["BurstId"])
    assert [b["BurstId"] for b in bursts] == list(range(bursts[0]["BurstId"], bursts[-1]["BurstId"] + 1))
    index = [int(i) for i in gzip.decompress(blobs["archive_echo_index"]).splitlines()]
    lengths = [len(list(group)) for _, group in groupby(enumerate(index), lambda row: row[1] - row[0])]
    assert lengths == [1548] * 9
    fits, interpolation = fit_positions(blobs["position_example"], blobs["ASF_anonymous_precise_orbit_segment"])
    orbital_window = tuple(row["fitted_seconds_after_0830"] for row in fits)
    fit_baseline = matching_subsets(bursts, bounds, len(lengths), 7)
    assert fit_baseline["ordinal_n_candidate_ids"] == [112916, 112917, 112918, 112919]
    early_edges = {b["BurstId"] + 6: round(bounds[0] - secs(b["ContentDate"]["End"]), 9)
                   for b in bursts if b["BurstId"] + 6 in FACILITY_BURSTS}
    duration = sorted({round(secs(b["ContentDate"]["End"]) - secs(b["ContentDate"]["Start"]), 9) for b in bursts})
    start_times = [secs(b["ContentDate"]["Start"]) for b in bursts]
    return {"RAW": RAW, "CDSE_precise_orbit_record_id": ephemeris_record["Id"],
            "CDSE_parent_record_id": raw["Id"], "CDSE_parent_ContentDate": raw["ContentDate"],
            "ASF_parent_RangeDateTime": af, "response_receipts": receipts,
            "sum_public_response_body_bytes": sum(r["bytes"] for r in receipts.values()),
            "published_ECEF_endpoint_fits": fits, "orbit_interpolation": interpolation,
            "catalogue_IW2_VV_same_take": bursts, "catalogue_individual_burst_duration_seconds": duration,
            "adjacent_catalogue_burst_start_difference_seconds": sorted({round(t1-t0, 9) for t0, t1 in zip(start_times, start_times[1:])}),
            "interval_per_echo_gap_seconds_if_one_complete_1548_echo_burst": duration[0] / (lengths[0] - 1),
            "archived_echo_group_sizes": lengths, "target_group_ordinal": 7,
            "conditional_ordered_match_under_CDSE_window": fit_baseline,
            "conditional_ordered_match_under_ASF_rounded_window": matching_subsets(bursts, (28.0, 60.0), len(lengths), 7),
            "under_CDSE_window_expanded_one_second_each_end": matching_subsets(bursts, (bounds[0] - 1, bounds[1] + 1), len(lengths), 7),
            "under_PVT_fit_interval_as_if_complete": matching_subsets(bursts, orbital_window, len(lengths), 7),
            "minimum_early_extension_seconds_to_overlap_sixth_prior_burst": early_edges,
            "scope": "catalogue clocks and Orbit Vector fits; no independent group-to-packet UTC or vessel labels"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
