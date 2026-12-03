"""Measure first-order range ambiguity observability and fixed-veto requirements."""

import argparse
from hashlib import sha256
import json
from math import ceil, floor
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta

C = 299_792_458.
HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_receiver_common_mode"))
from study import DATES, date_source, read_geometry


def read_header(path):
    with path.open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        readers = {(1, 0): np.lib.format.read_array_header_1_0,
                   (2, 0): np.lib.format.read_array_header_2_0}
        shape, _, dtype = readers[version](stream)
        consumed = stream.tell()
    if len(shape) != 2 or shape[1] != 512 or dtype != np.complex64:
        raise ValueError("unexpected ordinary VH crop layout")
    return shape[0], consumed


def intervals(project, date, geo_class, annotation, utc):
    sources = sorted(date_source(project, date).glob("*-vh-*-VD_*_rescaled.npy"))
    if not sources:
        raise ValueError("missing exact ordinary VH sources")
    data, product, swath = [], [], []
    header_bytes = 0
    for path in sources:
        lines, count = read_header(path)
        header_bytes += count
        geo, (asset, beam, burst_id) = read_geometry(project, date, path, lines, geo_class)
        a = annotation(geo.safe_path)
        prf = float(a.findtext(".//prf"))
        image = a.find(".//imageInformation")
        spacing = float(image.findtext("rangePixelSpacing"))
        near = C * float(image.findtext("slantRangeTime")) / 2
        ncolumns = int(image.findtext("numberOfSamples"))
        left = geo.first_sample - 1
        if left < 0 or left+511 >= ncolumns or min(prf, spacing, near, lines) <= 0:
            raise ValueError("unexpected annotation range")
        burst = a.findall(".//burstList/burst")[burst_id]
        t0 = utc(burst, "sensingTime") + (geo.cropped_start-1)/prf
        t1 = t0 + (lines-1)/prf
        data.append((near+left*spacing, near+(left+511)*spacing, t0, t1, prf,
                     (ncolumns-1)*spacing, spacing))
        product.append(asset)
        swath.append(beam)
    return np.asarray(data), np.array(product), np.array(swath), header_bytes


def overlap(a0, a1, b0, b1):
    return (a0 <= b1) & (a1 >= b0)


def minmax(x):
    return [float(x.min()), float(x.max())]


def geometry(data, product, swath, header_bytes):
    left, right, t0, t1, prf, beam_width, sample_spacing = data.T
    same_product = product[:, None] == product
    same_beam = swath[:, None] == swath
    shifted = C/(2*prf)
    pad = 1/prf[:, None] + 1/prf
    gaps = np.maximum(np.maximum(t0[:, None]-t1, t0-t1[:, None]), 0.)
    nearby_clock = gaps <= pad
    date = {
        "eligible_crop_headers": len(data),
        "numpy_header_bytes_read": header_bytes,
        "waveform_bytes_read": 0,
        "prf_hz_minmax": minmax(prf),
        "slant_crop_width_km_minmax": minmax((right-left)/1000),
        "range_sample_spacing_m_minmax": minmax(sample_spacing),
        "full_swath_annotation_width_km_minmax": minmax(beam_width/1000),
        "range_alias_offset_km_minmax": minmax(shifted/1000),
        "offset_to_crop_width_minmax": minmax(shifted/(right-left)),
        "alias_offset_exceeds_full_swath_count": int(np.sum(shifted > beam_width)),
        "candidate_parent_support": {},
    }
    for sign, name in ((1, "farther_previous_pulse"), (-1, "nearer_subsequent_pulse")):
        range_match = overlap(left[:, None] + sign*shifted[:, None],
                              right[:, None] + sign*shifted[:, None], left, right)
        at = range_match & same_product
        cross = at & ~same_beam
        date["candidate_parent_support"][name] = {
            "same_crop": int(np.trace(at)),
            "another_crop_same_swath_range_only": int(np.any(at & same_beam, axis=1).sum()),
            "different_swath_range_only": int(np.any(cross, axis=1).sum()),
            "closest_cross_swath_range_match_gap_s": float(gaps[cross].min()) if cross.any() else None,
            "any_swath_range_within_two_pri_clock_proxy": int(np.any(at & nearby_clock, axis=1).sum()),
        }
    return date


def upper_bound(n, errors, alpha):
    return 1. if n == errors else float(beta.ppf(1-alpha, errors+1, n-errors))


def observations_required(errors, maximum_rate, alpha):
    lower, upper = errors, errors + 1
    while upper_bound(upper, errors, alpha) > maximum_rate:
        upper *= 2
    while upper-lower > 1:
        middle = (upper+lower)//2
        if upper_bound(middle, errors, alpha) <= maximum_rate:
            upper = middle
        else:
            lower = middle
    assert upper_bound(upper-1, errors, alpha) > maximum_rate
    assert upper_bound(upper, errors, alpha) <= maximum_rate
    return upper


def engineering():
    budget = PUBLIC / "west_rd_update_count_anchor/results.json"
    current = json.loads(budget.read_text(encoding="utf-8"))
    area = current["area_km2"]
    required_ships, max_counted = ceil(0.8*current["total_ships"]), floor(area/1000)
    limits = {}
    for name, point in (("original_538", current["previous_point"]),
                        ("updated_534", current["report"]["fixed_margin"]["recall"]["frozen"])):
        ships, alarms = point["tp"], point["fp"]
        allowance = ships-required_ships
        min_remove = alarms-max_counted
        reject = min_remove/alarms
        limits[name] = {
            "start_ships": ships, "start_counted": alarms,
            "start_counted_roles": {k: point["breakdown"][k] for k in ("explicit_nonship", "unmatched", "duplicate")},
            "max_unique_matched_ships_lost": allowance,
            "min_counted_removed": min_remove,
            "min_coverage_of_counted_even_if_perfect": reject,
            "min_conditional_counted_rejection": {
                str(c): reject/c if c >= reject else None for c in (1., .999, .995, .990, .95, .90)
            },
            "min_retention_of_matched_ships": required_ships/ships,
            "independent_binomial_planning_scenarios": {
                str(alpha): {
                    "matched_ship_observations_for_losses": {
                        str(i): observations_required(i, allowance/ships, alpha) for i in range(5)},
                    "counted_alarm_observations_for_survivors": {
                        str(i): observations_required(i, max_counted/alarms, alpha) for i in range(4)},
                }
                for alpha in (.05, .025)
            },
        }
    return {"target_ships": required_ships, "max_counted": max_counted, "area_km2":area,
            "release_sha256":sha256(budget.read_bytes()).hexdigest(), "fixed_pool":limits}


def run(project):
    sys.path.insert(0, str(project))
    from rc_geolocation import ChipGeometry, _annotation, _epoch

    assert overlap(0, 4, 4, 8) and not overlap(0, 3, 4, 8)
    out = {}
    for day in DATES:
        out[day] = geometry(*intervals(project, day, ChipGeometry, _annotation, _epoch))
        print(day, out[day]["eligible_crop_headers"], out[day]["candidate_parent_support"], flush=True)
    return {"protocol_sha256":sha256(HERE.joinpath("PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "geometry":out, "requirements":engineering(), "waveform_bytes_read":0,
            "candidate_or_identity_files_read":False, "new_detector_trained":False,
            "formal_confirmation_scored":False, "qualified_engineering_area_km2":None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE/"results.json")
    args = parser.parse_args()
    result = run(args.project)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")

