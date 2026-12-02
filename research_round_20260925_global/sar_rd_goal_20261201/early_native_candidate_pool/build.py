"""Generate blind early echo candidates, then admit measured two-class supervision."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / p) for p in ("west_echo_only_route", "echo_focus_guard")]
sys.path.insert(0, str(PUBLIC / "early_raw_training_inventory"))
import reconstruct as scan
from inventory import DATES, folders


def location(project, day, base):
    Affine, Transformer, _, _, shape, transform, _ = base.scan.geolibs()
    geom, signal = folders(project, day)
    feature, = scan.read(geom / "private/water_ne.geojson")["features"]
    water = shape(feature["geometry"])
    center = water.centroid
    epsg = (32600 if center.y >= 0 else 32700) + int((center.x + 180) // 6) + 1
    forward = Transformer.from_crs(4326, epsg, always_xy=True)
    inverse = Transformer.from_crs(epsg, 4326, always_xy=True)
    sea = transform(forward.transform, water)
    bounds = np.asarray(sea.bounds)
    west, south = np.floor(bounds[:2] / 20) * 20 - 600
    east, north = np.ceil(bounds[2:] / 20) * 20 + 600
    grid = Affine(10, 0, west, 0, -10, north)
    dims = (int((north - south) / 10), int((east - west) / 10))
    return signal, feature, water, sea, grid, dims, forward, inverse


def charts(project, raw, day):
    _, signal = folders(project, day)
    shapes = scan.read(signal / "native_shapes.json")
    restored = {p.stem: p for p in (raw / "vv" / day).glob("*.npy")}
    expected = scan.read(HERE / "restore_vv_summary.json")["date_totals"][day]["native_vv_arrays"]
    assert len(restored) == expected and set(restored) <= set(shapes)
    native = signal / "native"
    vh_by_id = {re.search(r"-VD_(\d+)_rescaled", p.name)[1]: p
                for p in native.glob("*-vh-*-VD_*_rescaled.npy")}
    assert set(vh_by_id) == set(shapes)
    for key, n in shapes.items():
        if key not in restored:
            continue
        assert n[1] == 512
        header = native / f"DB_OPENSAR_VD_{key}.xml"
        vh = vh_by_id[key]
        vv = restored[key]
        for path in (vv, vh):
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            assert arr.shape == tuple(n) and arr.dtype == np.complex64
        vv_power = project / "early_dual_inputs/private/extra" / day / "vv" / f"{key}.npy"
        beam = int(re.search(r"-IW([123])-VD_", vh.name)[1])
        yield key, (beam, n[0], vv, vh, header), (
            header, n, signal / "images" / f"{key}.npy", vv_power)


def stamp(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def blind_day(data, project, day, evaluate):
    base, _, invert, geometry = scan.setup(project)
    layout = location(project, day, base)
    _, _, _, sea, grid, dims, _, _ = layout
    cache = data / HERE.name
    selected = [item for _, _, item in charts(project, cache, day)]
    target, qa = scan.project_echo(day, project, lambda _: layout, invert, geometry, selected)
    banks, mask, _ = scan.scan_projected(base, sea, grid, dims, target, evaluate)
    bank = cache / f"{day}_blind.npz"
    np.savez_compressed(bank, calls=banks["full"], water=mask)
    report = dict(day=day, blind_bank_sha256=stamp(bank), **qa,
                  covered_cells_20m=int(mask.sum()), sealed_blind_candidates=len(banks["full"]),
                  labels_read=False, focused_pixels_read=False, proposal_model_seeds=base.SEEDS,
                  formal_confirmation_run=False)
    dump(HERE / f"blind_{day}.json", report)
    print(day, report["covered_cells_20m"], report["sealed_blind_candidates"], flush=True)


def in_calibration(base, day, lon, lat):
    Affine = base.scan.geolibs()[0]
    _, _, _, _, _, grid, _, forward, _ = base.scan.geometry(day)
    c, r = np.floor((~(grid * Affine.scale(2))) * forward.transform(lon, lat)).astype(int)
    group = np.array([base.split(day, row, col) == "cal" for row, col in zip(r, c, strict=True)])
    return group & base.adapt.inside(r, c)


def xyz(lon, lat):
    lo, la = np.deg2rad([lon, lat])
    return 6371008.8 * np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)))


def label_day(data, project, day):
    from shapely.prepared import prep
    import confirm as phase

    base, _, _, _ = scan.setup(project)
    from score_ground import reference_by_product

    Affine = base.scan.geolibs()[0]
    cache = data / HERE.name
    geom, _ = folders(project, day)
    product = scan.read(geom / "private/selection.json")["product"]
    _, _, water, _, grid, _, forward, inverse = location(project, day, base)
    aff = grid * Affine.scale(2)
    bank = cache / f"{day}_blind.npz"
    ledger = scan.read(HERE / f"blind_{day}.json")
    assert ledger["labels_read"] is False and stamp(bank) == ledger["blind_bank_sha256"]
    with np.load(bank, allow_pickle=False) as z:
        calls, support = z["calls"], z["water"]
    cut = scan.read(PUBLIC / "paired_dense_teacher/thresholds.json")["locks"]["ordinary"]["cal_recall80"]
    calls = calls[calls[:, 0] >= cut]
    assert (np.diff(calls[:, 0]) <= 0).all()

    def locate(_, points):
        xy = np.column_stack(aff * (points[:, 1] + .5, points[:, 0] + .5))
        lon, lat = inverse.transform(*xy.T)
        return xy, lon, lat, forward

    _, lon, lat, _ = locate(day, calls[:, 1:].astype(int))
    refs = reference_by_product(geom / "private/source.csv", {product: prep(water)})[product]
    roles = np.array([item[0] for item in refs])
    refxyz = np.stack([item[1] for item in refs])
    lon_ref = np.rad2deg(np.arctan2(refxyz[:, 1], refxyz[:, 0]))
    lat_ref = np.rad2deg(np.arctan2(refxyz[:, 2], np.hypot(refxyz[:, 0], refxyz[:, 1])))
    c, r = np.floor((~aff) * forward.transform(lon_ref, lat_ref)).astype(int)
    inside = (r >= 0) & (r < support.shape[0]) & (c >= 0) & (c < support.shape[1])
    visible = inside.copy()
    visible[inside] = support[r[inside], c[inside]]
    eligible = np.ones(len(calls), dtype=bool)
    if day == "20200719":
        eligible = in_calibration(base, day, lon, lat)
        visible &= in_calibration(base, day, lon_ref, lat_ref)
    near = cKDTree(refxyz).query_ball_point(xyz(lon, lat), 200.)
    funnel = Counter({"outside_proposal_calibration_blocks": int((~eligible).sum())})
    proposed, match = [], []
    for i in np.flatnonzero(eligible):
        ids = near[i]
        if len(ids) != 1:
            funnel["without_reference" if not ids else "multiple_references"] += 1
        elif roles[ids[0]] not in ("ship", "nonship"):
            funnel["uncertain"] += 1
        elif not visible[ids[0]]:
            funnel["reference_outside_eligible_water"] += 1
        else:
            proposed.append(i)
            match.append(ids[0])
    candidates = calls[proposed]
    sources = {key: item for key, item, _ in charts(project, cache, day)}
    widths = [item[1] for item in sources.values()]
    _, features, measured, nominal, _, check = phase.probe_calls(
        day, candidates, sources=(sources, dict(chips=len(sources), rows_min=min(widths),
                                               rows_max=max(widths))), locate=locate)
    keep, admitted = [], set()
    for i, ref in enumerate(match):
        if not measured[i]:
            funnel["missing_same_chip_256"] += 1
        elif ref in admitted:
            funnel["same_reference_already_admitted"] += 1
        else:
            keep.append(i)
            admitted.add(ref)
    funnel["admitted"] = len(keep)
    assert sum(funnel.values()) == len(calls)
    is_ship = roles[np.asarray(match, dtype=int)[keep]] == "ship"
    train_path = cache / f"{day}_train.npz"
    np.savez_compressed(train_path, calls=candidates[keep], features=features[keep],
                        is_ship=is_ship, nominal=nominal[keep])
    lo = lambda seq: dict(Counter("ship" if x else "explicit_nonship" for x in seq))
    report = dict(day=day, blind_bank_sha256=ledger["blind_bank_sha256"],
                  threshold=float(cut), candidates_above_threshold=len(calls), attrition=funnel,
                  supported_visible_references=dict(Counter(roles[visible])),
                  admitted_roles=lo(is_ship), nominal_admitted_roles=lo(is_ship[nominal[keep]]),
                  measured_13_point=check, match_radius_m=200.,
                  model_previously_saw_other_blocks_on_same_acquisition=day == "20200719",
                  formal_confirmation_run=False)
    dump(HERE / f"admission_{day}.json", report)
    print(day, report["admitted_roles"], report["nominal_admitted_roles"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("blind", "label"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("days", choices=DATES, nargs="+")
    parser.add_argument("--gpu-python", type=Path)
    args = parser.parse_args()
    if args.stage == "blind":
        from infer import backend
        with backend(args.data, args.project, args.gpu_python) as evaluate:
            for day in args.days:
                blind_day(args.data, args.project, day, evaluate)
    else:
        for day in args.days:
            label_day(args.data, args.project, day)
