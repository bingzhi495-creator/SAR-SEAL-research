"""Probe real original-model scores near confirmed, unrepresented May11 nonships."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAY = "20200511"
RADIUS, OFFSET, NORM = 16, 2, 10
FIELD = RADIUS + OFFSET
CONTEXT = FIELD + NORM
CAP = 12
WIDTHS = (.25, .5, 1.)
MAX_ANCHOR_ERROR = 2.e-5
PRIOR = PUBLIC / "west_prejuly_operating_margin"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, result):
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def method(path):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / path)))


def offsets(radius):
    return np.moveaxis(np.mgrid[-radius:radius+1, -radius:radius+1], 0, -1)


def projected(indices, origin):
    return origin + 20. * (indices[..., ::-1] + .5) * [1., -1.]


def coordinates(lon, lat):
    lo, la = np.deg2rad(lon), np.deg2rad(lat)
    return 6371008.8 * np.column_stack((np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)))


def lonlat(xyz):
    x, y, z = xyz.T
    return np.rad2deg(np.arctan2(y, x)), np.rad2deg(np.arctan2(z, np.hypot(x, y)))


def choose(calls, labels, refs, geo, surface, api):
    water, origin, inverse, forward = geo
    roles, points = zip(*refs, strict=True)
    points = np.asarray(points)
    lon, lat = inverse.transform(*projected(calls[:, 1:], origin).T)
    archived_xyz = coordinates(lon, lat)
    tree = cKDTree(points)
    near = tree.query_ball_point(archived_xyz, 200.)
    if (any(len(ids) != 1 for ids in near) or len(set(ids[0] for ids in near)) != len(calls)
            or not np.array_equal(np.array(roles)[[ids[0] for ids in near]] == "ship", labels)):
        raise ValueError("Public references changed from prior verified unique admitted targets")
    represented = {ids[0] for ids in near}
    unused = [i for i, role in enumerate(roles) if role == "nonship" and i not in represented]
    distinct = tree.query(points[unused], k=2)[0][:, 1] > 260.
    clear = cKDTree(archived_xyz).query(points[unused])[0] > 300.
    remaining = np.asarray(unused)[distinct & clear]
    lon, lat = lonlat(points[remaining])
    grid = np.floor((np.column_stack(forward(lon, lat)) - origin) / [20., -20.]).astype(int)[:, ::-1]
    near_xy = grid[:, None, None] + offsets(RADIUS)
    valid = (near_xy // 512 == grid[:, None, None] // 512).all(axis=-1)
    wet = projected(near_xy, origin)
    good = valid & api["shapely"].intersects_xy(water, wet[..., 0], wet[..., 1])
    count = good.reshape(len(grid), -1)
    valid = good[:, RADIUS, RADIUS] & (count[:, surface.NEAR].sum(1) >= 30) & (count[:, surface.FAR].sum(1) >= 60)
    eligible = np.flatnonzero(valid)
    order = sorted(eligible, key=lambda i: (-int(count[i].sum()), *grid[i]))
    seen, first, later = set(), [], []
    for i in order:
        cell = tuple(grid[i] // 512)
        if cell not in seen:
            seen.add(cell)
            first.append(i)
        else:
            later.append(i)
    chosen = np.array((first + later)[:CAP], dtype=int)
    return grid[chosen], remaining[chosen], {
        "same_date_explicit_nonship_total": sum(role == "nonship" for role in roles),
        "already_admitted_nonships": int((~labels).sum()),
        "unrepresented_nonship": len(unused),
        "unrepresented_and_other_references_over_260m": int(distinct.sum()),
        "also_all_archived_candidates_over_300m": len(remaining),
        "eligible_land_geometry_and_core": len(eligible),
        "eligible_independent_512_cells": len(seen),
        "selected_count": len(chosen),
    }


def scene_for(may, calls, geo, api, zone):
    water, origin, inverse, forward = geo
    ground = calls[:, None, None, 1:].astype(int) + offsets(CONTEXT)
    fine = np.moveaxis(np.mgrid[:2, :2], 0, -1).reshape(4, 2)
    keys, back = np.unique((2 * ground[..., None, :] + fine).reshape(-1, 2), axis=0, return_inverse=True)
    points = origin + 10. * (keys[:, ::-1] + .5) * [1., -1.]
    selected = np.flatnonzero(api["shapely"].intersects_xy(water, *points.T))
    lon, lat = inverse.transform(*points[selected].T)
    count = len(points)
    return may.Search(calls, selected, back.reshape(len(calls), 2*CONTEXT+1, 2*CONTEXT+1, 4),
                      np.zeros((count, 2), dtype=np.int16), np.full(count, -1, dtype=int),
                      np.zeros(count, dtype=np.int16), 10., origin, forward, lon, lat,
                      cKDTree(points[selected]), zone)


def windows(scene, normalize):
    visible = scene.priority[scene.inverse] > 0
    codes = scene.amplitude_codes[scene.inverse]
    fine = np.power(10., np.where(visible[..., None], codes, 0.).astype("f8") / 10.)
    db = 10. * np.log10(np.maximum(fine.mean(axis=-2), 1.e-20))
    coarse = visible.all(axis=-1)
    centre = slice(NORM, -NORM)
    features = np.empty((len(db), 2, 2*FIELD+1, 2*FIELD+1), dtype=np.float32)
    valid = np.empty((len(db), 2*FIELD+1, 2*FIELD+1), dtype=bool)
    for i in range(len(db)):
        for p in (0, 1):
            field, usable = normalize(db[i, :, :, p], coarse[i])
            features[i, p] = field[centre, centre]
            valid[i] = usable[centre, centre]
    return features, valid


def well_supported(surface, feature, valid, row, col, nominal_center, row_delta, col_delta):
    view = np.s_[row-RADIUS:row+RADIUS+1, col-RADIUS:col+RADIUS+1]
    actual = nominal_center + (row_delta, col_delta)
    grid = actual + offsets(RADIUS)
    mask = valid[view] & (grid//512 == actual//512).all(axis=-1)
    extracted, flags = surface.summarize(feature[:, view[0], view[1]].reshape(1, 2, -1), mask.reshape(1, -1))
    return bool(flags["valid"][0] and np.isfinite(extracted).all())


def cnn(project, data, may, api, features):
    sys.path.insert(0, str(project / "ossdd_dense_detector"))
    from dense import CenterModel

    torch = api["torch"]
    torch.set_num_threads(2)
    models = []
    for seed in (271, 619):
        network = CenterModel()
        network.net[0] = torch.nn.Conv2d(2, 12, 3, padding=1)
        path = may.ordinary(data / "dense_polar_channels" / f"aligned_{seed}.pt")
        network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(network.eval())
    with torch.inference_mode():
        net_input = torch.from_numpy(features)
        return torch.stack([m(net_input) for m in models]).mean(dim=0)[:, 0].numpy()


def groups(values, high):
    values = np.asarray(values)
    return {"supported_positions": len(values), "below_high": int(np.count_nonzero(values < high)),
            "at_or_above_high": int(np.count_nonzero(values >= high)),
            "count_below_high_by_logit_distance": {
                w: int(np.count_nonzero((values < high) & (values >= high - w))) for w in WIDTHS
            }}


def measure(high, selected, assigned, refs, geo, surface, fields, valid, scores, anchors):
    centres, peaks = [], []
    anchor_error = float(np.max(abs(scores[-len(anchors):, FIELD, FIELD] - anchors[:, 0])))
    tree = cKDTree(np.asarray([p for _, p in refs]))
    origin, inverse = geo[1:3]
    diagnostics = dict(observed_reference_centres=0, local_maxima=0, local_maxima_unique_200m=0)
    for i, nominal in enumerate(selected):
        ready = valid[i, FIELD, FIELD]
        diagnostics["observed_reference_centres"] += int(ready)
        if ready and well_supported(surface, fields[i], valid[i], FIELD, FIELD, nominal, 0, 0):
            centres.append(float(scores[i, FIELD, FIELD]))
        masked = np.where(valid[i], scores[i], -np.inf)
        local = valid[i] & (masked == maximum_filter(masked, size=9, mode="constant", cval=-np.inf))
        rb, cb = np.where(local[FIELD-OFFSET:FIELD+OFFSET+1, FIELD-OFFSET:FIELD+OFFSET+1])
        if not len(rb):
            continue
        diagnostics["local_maxima"] += 1
        rb, cb = rb - OFFSET, cb - OFFSET
        ranks = sorted(zip(rb, cb, strict=True), key=lambda rc: (
            -masked[rc[0]+FIELD, rc[1]+FIELD], rc[0]**2+rc[1]**2, *rc))
        r, c = ranks[0]
        lon, lat = inverse.transform(*projected((nominal + [r, c])[None], origin).T)
        neighbors = tree.query_ball_point(coordinates(lon, lat), 200.)[0]
        if neighbors != [assigned[i]]:
            continue
        diagnostics["local_maxima_unique_200m"] += 1
        if well_supported(surface, fields[i], valid[i], r+FIELD, c+FIELD, nominal, r, c):
            peaks.append(float(scores[i, r+FIELD, c+FIELD]))
    gate = anchor_error <= MAX_ANCHOR_ERROR
    return {
        "archived_control_max_raw_score_error": anchor_error,
        "archived_same_raw_score_gate_passed": gate,
        "measured_counts": diagnostics,
        "measured_reference_center_surface_rows": len(centres),
        "measured_unique_local_peak_surface_rows": len(peaks),
        "comparable_reference_center": groups(centres, high) if gate else None,
        "comparable_unique_local_peak": groups(peaks, high) if gate else None,
    }


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / p) for p in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    may = method("west_early_extreme_rank/may_maps.py")
    roles = method("west_early_extreme_rank/may_admission.py")
    baseline = method("west_may11_surface_admission/study.py")
    surface = method("west_ground_background_surface/study.py")
    roles.libraries(data, project)
    api = may.libraries(data, project)
    api["torch"].set_num_threads(2)
    archive = may.ordinary(data / "early_native_candidate_pool" / f"{DAY}_train.npz")
    with np.load(archive, allow_pickle=False) as arrays:
        calls, labels, nominal = arrays["calls"], arrays["is_ship"], arrays["nominal"]
    prior = load(PRIOR / "lock.json")
    signature = sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest()
    if signature != prior["ordinary_candidate_sha256"][DAY]:
        raise ValueError("The archived scores/candidate set changed")
    high = prior["score_thresholds"]["high"]
    anchors = calls[(~labels) & nominal & (calls[:, 0] >= high) & (calls[:, 0] <= high+.25)]
    if len(anchors) != 2:
        raise ValueError("Expected two exact archived-score controls")
    roster = roles.read(project / "intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    source, water, _, zone, origin, inverse = roles.recover_domain(project, DAY, roster)
    forward = api["transformer"].from_crs(4326, zone, always_xy=True).transform
    projected_water = api["transform"](forward, water)
    geo = (projected_water, origin, inverse, forward)
    refs, _ = roles.references(project, source, water)
    picked, assigned, selection = choose(calls, labels, refs, geo, surface, api)
    scene = scene_for(may, np.vstack((np.column_stack((np.zeros(len(picked)), picked)), anchors)), geo, api, zone)
    required = baseline.requested_members(may, project, scene, source["product"], roster, api)
    write(output / "lock.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"), "old_candidate_bank_sha256": signature,
        "frozen_candidate_selection_sha256": sha256(np.asarray(picked, dtype="<i8").tobytes()).hexdigest(),
        "geometry_selection": selection, "local_chart_count": len(required), "score_cut": high,
        "preselected_archive_control_count": len(anchors), "nominal_radius_to_move_peak_20m_cells": OFFSET,
        "old_score_anchor_error_tolerance": MAX_ANCHOR_ERROR, "score_read_before_lock": False,
    })
    print(selection, len(required), "local charts", flush=True)
    physical = baseline.stream_requested(may, project, scene, required, api)
    fields, valid = windows(scene, api["normalize"])
    score = cnn(project, data, may, api, fields)
    fit = measure(high, picked, assigned, refs, geo, surface, fields, valid, score, anchors)
    write(output / "results.json", {
        "geometry_selection": selection, "physical_archive": physical, "admission": fit,
        "full_scene_candidate_generation_or_nms": False, "new_training_or_formal_scoring": False,
    })
    print(fit, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="may_new_refs_verify_", dir=HERE) as temp:
            fresh = Path(temp)
            run(a.project, a.data, fresh)
            names = ("lock.json", "results.json")
            if any((fresh / n).read_bytes() != (HERE / n).read_bytes() for n in names):
                raise ValueError("Independent replay disagrees")
        write(HERE / "verification.json", {"byte_identical_independent_replay": True,
                                            "sha256": {n: digest(HERE / n) for n in (*names, "study.py")}})
    else:
        run(a.project, a.data, HERE)


if __name__ == "__main__":
    main()
