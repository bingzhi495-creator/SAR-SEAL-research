"""Read the fixed and +/- EGM2008-centered native VH windows on one September acquisition."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from unittest.mock import patch
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import CubicHermiteSpline, RegularGridInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

import datum


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAY = "20200910"
MAX_PAIRS = 12
LIMITS = (1., .5, 1)
METHODS = ("original", "egm2008_zero_normal_height", "sign_reversed")
FILES = ("native_lock.json", "native_results.json")


def base_annotation(project, beam):
    path = project/"engineering_local/safe_annotations"/datum.PRODUCTS[DAY]/beam
    root = ET.parse(datum.read_ordinary(path)).getroot()
    orbits = root.findall(".//orbitList/orbit")
    times = np.asarray([datum.timestamp(n.findtext("time")) for n in orbits])
    pos = np.asarray([[float(n.findtext(f"position/{f}")) for f in "xyz"] for n in orbits])
    vel = np.asarray([[float(n.findtext(f"velocity/{f}")) for f in "xyz"] for n in orbits])
    points = root.findall(".//geolocationGridPoint")
    rows = {}
    for node in points:
        rows.setdefault(int(node.findtext("line")), []).append(node)
    t, pixels, heights = [], None, []
    for nodes in rows.values():
        items = sorted(nodes, key=lambda p: int(p.findtext("pixel")))
        reference = [int(n.findtext("pixel")) for n in items]
        assert pixels is None or pixels == reference
        pixels = reference
        t.append(np.mean([datum.timestamp(n.findtext("azimuthTime")) for n in items]))
        heights.append([float(n.findtext("height")) for n in items])
    geo_grid = RegularGridInterpolator((np.asarray(t)-times[0], pixels), heights,
                                        bounds_error=False, fill_value=np.nan)
    period = float(root.findtext(".//rangePixelSpacing"))
    freq = float(root.findtext(".//radarFrequency"))
    return times[0], geo_grid, CubicHermiteSpline(times-times[0], pos, vel, extrapolate=False), period, freq


def heights_and_offset(params, geo, row, col, lon, lat, n):
    epoch, calc, orbit, spacing, freq = params
    times = geo.first_time + row*geo.line_interval-epoch
    h = calc(np.column_stack((times, geo.first_sample-1+col)))
    pos, speed = orbit(times), orbit(times, 1)
    xyz, normal = datum.shape_ecef(lon, lat)
    plain = pos - xyz - h[:, None]*normal
    raised = pos - xyz - n[:, None]*normal
    old_range, new_range = np.linalg.norm(plain, axis=1), np.linalg.norm(raised, axis=1)
    one_sample_m = (new_range - old_range) / spacing
    # Doppler shift reported as a diagnostic; the actual frequency bins stay fixed.
    old_speed = np.einsum("ij,ij->i", plain, speed) / old_range
    new_speed = np.einsum("ij,ij->i", raised, speed) / new_range
    doppler_hz = 2*freq/datum.C * (new_speed-old_speed)
    return h, one_sample_m, doppler_hz


def reference_pairs(r, project, data, complete, calls, lon, lat):
    origin = r.engine.audit.origin(data, DAY, r.engine.original(data, DAY, "full"))
    references = r.engine.audit.references(project, data, DAY, origin)["full"]
    roles, locations = map(np.asarray, zip(*references, strict=True))
    from early_reference import xyz

    closest_dist, nearest = cKDTree(locations).query(xyz(lon, lat), k=2)
    matching = (closest_dist[:, 0] <= 200.) & (closest_dist[:, 1] > 200.)
    available = np.array(sorted(complete), dtype=int)
    matching_rows = available[matching[available]]
    # The original candidate table is descending-score, with unique coordinates.
    _, positions = np.unique(nearest[matching_rows, 0], return_index=True)
    one_per_event = matching_rows[np.sort(positions)]
    group = {role: one_per_event[roles[nearest[one_per_event, 0]] == role] for role in ("ship", "nonship")}
    a, b = group["ship"], group["nonship"]
    report = dict(author_roles=dict(Counter(roles.tolist())),
                  supported_unique_objects={k: len(v) for k, v in group.items()})
    if not len(a) or not len(b):
        return [], report
    code = lambda key: np.array([complete[i][5] for i in key])
    shift = lambda key: np.array([complete[i][3] for i in key])
    same_beam = code(a)[:, None] == code(b)[None]
    score_gap = abs(calls[a, 0, None] - calls[b, 0][None])
    shift_gap = abs(shift(a)[:, None] - shift(b)[None])
    eligible = same_beam & (score_gap <= LIMITS[1]) & (shift_gap <= LIMITS[2])
    cost = np.where(eligible, score_gap + .01*shift_gap, 1e6)
    ai, bi = linear_sum_assignment(cost)
    items = sorted((float(cost[i, j]), int(a[i]), int(b[j]))
                   for i, j in zip(ai, bi, strict=True) if eligible[i, j])[:MAX_PAIRS]
    report.update(qualified_role_pairs_before_max=int(eligible[ai, bi].sum()),
                  score_gap_max=(max(abs(calls[a, 0]-calls[b, 0]) for _, a, b in items) if items else None))
    return [(a,b) for _, a, b in items], report


def native(project, data, out):
    sys.path[:0] = [str(project/x) for x in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    lock = json.loads(datum.read_ordinary(HERE/"datum.json").read_bytes())
    assert lock["before_any_object_reference_or_waveform"]
    assert all(v["ref_models"]["annotated_h_as_ellipsoid"]["abs_slant_error_rms_m"] < .001
               for v in lock["group"][DAY].values() if v["water_buffered_tie_points"])
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    sys.path.insert(0, str(PUBLIC/"west_short_vh_guard_iq_prediction"))
    import guard_iq as guard

    metric = runpy.run_path(str(PUBLIC/"west_chart_native_rd_tiepoint/measure_native.py"))["contrasts"]
    radar = r.native.radar
    original = r.engine.original(data, DAY, "full")
    calls = original[original[:, 0] >= r.CUT]
    np.testing.assert_array_equal(calls[:, 1:], calls[:, 1:].astype(int))
    xy, lon, lat, zone = guard.ground_positions(r, project, data, DAY, calls[:, 1:].astype(int))
    geoid = datum.Grid()
    n = geoid.eval(lon, lat)
    national = {beam: base_annotation(project, beam) for beam in ("IW1.xml", "IW2.xml", "IW3.xml")}
    best_room = np.full(len(calls), -np.inf)
    records = {}
    met_offshore = np.zeros(len(calls), bool)
    geometry_axes = np.zeros((len(calls), len(METHODS)), bool)
    product_geometries = {}
    get_parameters = radar.sensor_parameters

    def capture_sensor(*args):
        params = get_parameters(*args)
        product_geometries[id(params[0])] = params
        return params

    def geometries():
        with patch.object(radar, "sensor_parameters", capture_sensor):
            for record in guard.chip_centers(
                    r, guard.BASE.source_dir(project, DAY), DAY, xy, lon, lat, zone,
                    expected_product=datum.PRODUCTS[DAY]):
                yield record
                product_geometries.clear()

    for raw, geo, ids, rows, centers, cols in geometries():
        echo_row, focus_col = radar.inverse_bilinear(geo, lat[ids], lon[ids])
        np.testing.assert_allclose(echo_row, rows, atol=2e-10)
        beam = geo.safe_path.name
        h, shift, df = heights_and_offset(national[beam], geo, rows, focus_col, lon[ids], lat[ids], n[ids])
        valid = np.isfinite(shift) & np.isfinite(h) & (abs(h) <= LIMITS[0])
        met_offshore[ids[valid]] = True
        rounded = np.rint(np.where(valid, shift, 0.)).astype(int)
        families = np.column_stack((cols, cols+rounded, cols-rounded))
        check = [guard.window_parts(geo, centers, families[:, j], 64, 17) for j in range(len(METHODS))]
        workable = np.column_stack([case[-1] for case in check])
        geometry_axes[ids] |= workable & valid[:, None]
        joint = valid & (rounded != 0) & workable.all(axis=1)
        room = np.minimum.reduce((rows, 511 - rows, centers-32, len(raw)-centers-32, cols-8, 503-cols))
        _, frequencies, _ = radar.phase_coordinates(product_geometries[id(geo)], centers-.5, rows, focus_col)
        for at in np.flatnonzero(joint & (room > best_room[ids])):
            i = int(ids[at])
            best_room[i] = room[at]
            records[i] = (raw, centers[at], families[at], int(rounded[at]), float(shift[at]),
                          beam, float(h[at]), float(df[at]), float(frequencies[at]))

    commitment = [[i, int(record[1]), *record[2].tolist(), record[5]] for i, record in sorted(records.items())]
    native_lock = out/"native_lock.json"
    datum.dump(native_lock, dict(
        development_date=DAY, number_of_original_raw_high_proposals=len(calls), baseline_cut=r.CUT,
        approx_zero_height_guard_m=LIMITS[0], prepared_same_chip_three_windows=len(records),
        zero_like_in_at_least_one_chip=int(met_offshore.sum()),
        prepared_geometry_by_arm={arm: int(geometry_axes[:, j].sum()) for j, arm in enumerate(METHODS)},
        shift_samples=(datum.five(np.array([v[4] for v in records.values()])) if records else None),
        geopotential_grid_receipts=geoid.receipts, date_datum_lock_sha256=datum.digest(HERE/"datum.json"),
        coordinate_commitment_sha256=sha256(json.dumps(commitment).encode()).hexdigest(),
        protocol_sha256=datum.digest(HERE/"PROTOCOL_NATIVE_ZH.md"),
        references_and_waveform_values_read_before_lock=False, formal_confirmation_scored=False))
    print("Wrote blind native geometry lock with", len(records), "common-support candidate positions.", flush=True)

    pairs, pairing = reference_pairs(r, project, data, records, calls, lon, lat)
    signal, scores, items = {}, {}, {}
    for a, b in pairs:
        for i in (a, b):
            raw, center, columns, _, _, _, _, _, freq = records[i]
            t, x = center+np.arange(-32, 32), columns[:, None]+np.arange(-8, 9)
            snippets = raw[t[None, :, None], x[:, None, :]]
            signal[i] = (np.isfinite(snippets).all(axis=(1, 2)) & np.any(snippets != 0, axis=(1, 2))).tolist()
            scores[i] = metric(snippets, np.full(len(METHODS), freq))
    complete_pairs = [(a,b) for a,b in pairs if np.all(np.isfinite(scores[a])) and np.all(np.isfinite(scores[b]))
                      and all(signal[a]) and all(signal[b])]
    for index, name in enumerate(("ship", "explicit_nonship")):
        chosen = [pair[index] for pair in complete_pairs]
        if not chosen:
            items[name] = dict(paired_with_three_measured_windows=0)
            continue
        values = np.stack([scores[i] for i in chosen])
        items[name] = dict(
            paired_with_three_measured_windows=len(chosen),
            arm_target_vs_guard_db={arm: datum.five(values[:, j]) for j, arm in enumerate(METHODS)},
            arm_minus_original_db={arm: datum.five(values[:, j]-values[:, 0]) for j, arm in enumerate(METHODS[1:], 1)},
            corrected_better_than_original=int((values[:, 1] > values[:, 0]).sum()),
            corrected_better_than_sign_reversed=int((values[:, 1] > values[:, 2]).sum()),
            shift_samples=datum.five(np.array([records[i][4] for i in chosen])),
            theoretical_doppler_shift_hz=datum.five(np.array([records[i][7] for i in chosen])))
    counts = {arm: sum(int(signal[i][j]) for i in signal) for j, arm in enumerate(METHODS)}
    datum.dump(out/"native_results.json", dict(geometry_lock_sha256=datum.digest(native_lock), pairing=pairing,
                pairs_selected=len(pairs), per_arm_finite_nonzero_reads=counts,
                complete_paired_objects=len(complete_pairs)*2, target_guard_stats=items,
                waveform_values_persisted=False, formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE/f).exists() for f in FILES):
        raise FileExistsError("Preserve the original September controlled probe.")
    with TemporaryDirectory(prefix="vertical_native_", dir=HERE) as p:
        temp = Path(p)
        native(args.project, args.data, temp)
        if args.verify:
            proof = {}
            for f in FILES:
                item = temp/f
                if item.read_bytes() != (HERE/f).read_bytes():
                    raise ValueError(f"Independent native analysis differs in {f}")
                proof[f] = datum.digest(item)
            datum.dump(HERE/"native_verification.json", dict(byte_exact=proof, formal_confirmation_scored=False))
        else:
            for f in FILES:
                (temp/f).replace(HERE/f)
